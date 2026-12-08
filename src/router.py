"""PyTorch Top-K MoE Router with Auxiliary-Loss-Free Dynamic Bias Load Balancing."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.metrics import LoadBalanceMetrics, compute_load_balance_metrics

ScoringType = Literal["sigmoid", "softmax"]
BalancingMode = Literal["aux_free", "aux_loss", "none"]
BiasUpdateRule = Literal["sign", "proportional", "pi"]


@dataclass
class RouterConfig:
    """Configuration for Top-K Sparse MoE routing and load balancing."""

    model_dim: int
    num_experts: int = 8
    top_k: int = 2
    scoring: ScoringType = "sigmoid"
    balancing_mode: BalancingMode = "aux_free"
    bias_update_rule: BiasUpdateRule = "sign"
    bias_gamma: float = 0.005
    bias_kp: float = 0.03
    bias_ki: float = 0.008
    bias_integral_decay: float = 0.70
    bias_deadband: float = 0.04
    bias_clamp: float = 8.0
    zero_center_bias: bool = True
    aux_loss_alpha: float = 0.01
    z_loss_lambda: float = 0.001
    renormalize_topk_weights: bool = True
    routed_scaling_factor: float = 1.0
    capacity_factor: float | None = 1.25
    jitter_noise: float = 0.0

    def __post_init__(self) -> None:
        if self.model_dim <= 0:
            raise ValueError(f"model_dim must be positive, got {self.model_dim}")
        if self.num_experts <= 0:
            raise ValueError(f"num_experts must be positive, got {self.num_experts}")
        if not (1 <= self.top_k <= self.num_experts):
            raise ValueError(f"top_k ({self.top_k}) must satisfy 1 <= top_k <= num_experts ({self.num_experts})")
        if self.scoring not in ("sigmoid", "softmax"):
            raise ValueError(f"Unsupported scoring: {self.scoring}")
        if self.balancing_mode not in ("aux_free", "aux_loss", "none"):
            raise ValueError(f"Unsupported balancing_mode: {self.balancing_mode}")
        if self.bias_update_rule not in ("sign", "proportional", "pi"):
            raise ValueError(f"Unsupported bias_update_rule: {self.bias_update_rule}")
        if self.capacity_factor is not None and self.capacity_factor <= 0.0:
            raise ValueError(f"capacity_factor must be > 0 or None, got {self.capacity_factor}")
        if self.bias_gamma < 0.0:
            raise ValueError(f"bias_gamma must be non-negative, got {self.bias_gamma}")
        if not (0.0 <= self.bias_integral_decay <= 1.0):
            raise ValueError(f"bias_integral_decay must be in [0, 1], got {self.bias_integral_decay}")


@dataclass
class AuxLossStats:
    """Breakdown of differentiable auxiliary load-balancing loss components."""

    aux_loss: torch.Tensor
    z_loss: torch.Tensor
    fraction_tokens_per_expert: torch.Tensor
    mean_prob_per_expert: torch.Tensor


@dataclass
class CapacityDispatchPlan:
    """Rank-prioritized token-to-expert capacity dispatch metadata."""

    capacity: int
    kept_token_indices: torch.Tensor
    kept_expert_indices: torch.Tensor
    kept_slot_indices: torch.Tensor
    kept_weights: torch.Tensor
    dropped_mask: torch.Tensor
    realized_counts: torch.Tensor
    dropped_assignments: int


@dataclass
class RouterOutput:
    """Full structured output of TopKRouter.forward()."""

    topk_indices: torch.Tensor
    topk_weights: torch.Tensor
    raw_logits: torch.Tensor
    unbiased_scores: torch.Tensor
    selection_scores: torch.Tensor
    assigned_counts: torch.Tensor
    aux_loss: torch.Tensor
    z_loss: torch.Tensor
    aux_loss_diagnostic: torch.Tensor
    dispatch_plan: CapacityDispatchPlan | None
    metrics: LoadBalanceMetrics
    bias_snapshot: torch.Tensor


def compute_switch_aux_loss(
    prob_distribution: torch.Tensor,
    topk_indices: torch.Tensor,
    num_experts: int,
    alpha: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute Switch/GShard load-balancing loss: L_aux = alpha * E * sum(f_i * P_i).

    Both f_i and P_i are normalized to sum to 1 across experts so that exact uniform
    routing yields L_aux == alpha regardless of top_k or num_experts.
    """
    num_tokens, top_k = topk_indices.shape
    if num_tokens == 0:
        zero = prob_distribution.sum() * 0.0
        empty = torch.zeros(num_experts, device=prob_distribution.device, dtype=prob_distribution.dtype)
        return zero, empty, empty

    one_hot = F.one_hot(topk_indices, num_classes=num_experts).to(dtype=prob_distribution.dtype)
    # f_i = (1 / (K * T)) * sum_{t,k} I[topk_{t,k} == i]
    f_i = one_hot.sum(dim=(0, 1)) / float(num_tokens * top_k)
    # P_i = (1 / T) * sum_t p_{t,i}
    p_i = prob_distribution.mean(dim=0)

    aux_loss = float(alpha * num_experts) * torch.sum(f_i.detach() * p_i)
    return aux_loss, f_i.detach(), p_i


def compute_router_z_loss(logits: torch.Tensor, z_loss_lambda: float) -> torch.Tensor:
    """Compute ST-MoE router z-loss: (lambda / T) * sum_t (logsumexp(z_t))^2."""
    if logits.shape[0] == 0 or z_loss_lambda <= 0.0:
        return logits.sum() * 0.0
    log_z = torch.logsumexp(logits, dim=-1)
    return float(z_loss_lambda) * torch.mean(log_z * log_z)


def build_capacity_dispatch_plan(
    topk_indices: torch.Tensor,
    topk_weights: torch.Tensor,
    num_experts: int,
    capacity_factor: float,
) -> CapacityDispatchPlan:
    """Build rank-prioritized vectorized capacity-bounded dispatch plan.

    Choices are processed in rank-major order (all primary choices k=0 across the batch
    receive buffer slots before secondary choices k=1, ...), preventing secondary
    assignments from evicting primary assignments under skewed loads.
    """
    num_tokens, top_k = topk_indices.shape
    device = topk_indices.device
    capacity = max(1, math.ceil(capacity_factor * (num_tokens * top_k) / num_experts))

    if num_tokens == 0:
        empty_idx = torch.empty(0, dtype=torch.long, device=device)
        empty_w = torch.empty(0, dtype=topk_weights.dtype, device=device)
        return CapacityDispatchPlan(
            capacity=capacity,
            kept_token_indices=empty_idx,
            kept_expert_indices=empty_idx,
            kept_slot_indices=empty_idx,
            kept_weights=empty_w,
            dropped_mask=torch.empty((0, top_k), dtype=torch.bool, device=device),
            realized_counts=torch.zeros(num_experts, dtype=torch.long, device=device),
            dropped_assignments=0,
        )

    # Flatten in rank-major order: [choice_0 for all T tokens, choice_1 for all T tokens, ...]
    flat_experts = topk_indices.t().reshape(-1)
    flat_weights = topk_weights.t().reshape(-1)
    flat_tokens = torch.arange(num_tokens, device=device, dtype=torch.long).repeat(top_k)

    expert_one_hot = F.one_hot(flat_experts, num_classes=num_experts).to(dtype=torch.long)
    cumulative_positions = torch.cumsum(expert_one_hot, dim=0) - 1
    slot_indices = cumulative_positions.gather(dim=1, index=flat_experts.unsqueeze(1)).squeeze(1)

    kept_flat = slot_indices < capacity
    kept_token_indices = flat_tokens[kept_flat]
    kept_expert_indices = flat_experts[kept_flat]
    kept_slot_indices = slot_indices[kept_flat]
    kept_weights = flat_weights[kept_flat]

    # Map back to (T, K) boolean drop mask
    dropped_mask = (~kept_flat).view(top_k, num_tokens).t()
    realized_counts = torch.bincount(kept_expert_indices, minlength=num_experts)
    dropped_assignments = int((~kept_flat).sum().item())

    return CapacityDispatchPlan(
        capacity=capacity,
        kept_token_indices=kept_token_indices,
        kept_expert_indices=kept_expert_indices,
        kept_slot_indices=kept_slot_indices,
        kept_weights=kept_weights,
        dropped_mask=dropped_mask,
        realized_counts=realized_counts,
        dropped_assignments=dropped_assignments,
    )


class TopKRouter(nn.Module):
    """Sparse Top-K Router supporting Aux-Free Bias Load Balancing and Switch Aux Loss.

    In ``aux_free`` mode (DeepSeek-V3 style):
      1. Selection uses biased affinities: ``s'_{t,i} = s_{t,i} + b_i``.
      2. Combining weights ``g_{t,i}`` use strictly **unbiased** affinities ``s_{t,i}``.
      3. Bias ``b`` is updated outside autograd (``torch.no_grad``) from observed load error
         ``e_i = c_bar - c_i``, optionally zero-centered to prevent global drift.
    """

    def __init__(self, config: RouterConfig) -> None:
        super().__init__()
        self.config = config
        self.weight = nn.Parameter(torch.empty(config.num_experts, config.model_dim))
        nn.init.normal_(self.weight, mean=0.0, std=1.0 / math.sqrt(config.model_dim))

        self.register_buffer("expert_bias", torch.zeros(config.num_experts, dtype=torch.float32))
        self.register_buffer("bias_integral_err", torch.zeros(config.num_experts, dtype=torch.float32))
        self.register_buffer(
            "ema_expert_load",
            torch.full((config.num_experts,), float(config.top_k) / config.num_experts, dtype=torch.float32),
        )
        self.register_buffer("update_steps", torch.zeros((), dtype=torch.long))

    @torch.no_grad()
    def reset_load_balancer_state(self) -> None:
        """Reset dynamic bias and load-tracking buffers to neutral initial values."""
        self.expert_bias.zero_()
        self.bias_integral_err.zero_()
        self.ema_expert_load.fill_(float(self.config.top_k) / self.config.num_experts)
        self.update_steps.zero_()

    @torch.no_grad()
    def update_expert_bias(self, expert_counts: torch.Tensor) -> torch.Tensor:
        """Update non-differentiable routing biases based on realized expert load counts.

        Args:
            expert_counts: Tensor of shape ``(num_experts,)`` containing token assignments.

        Returns:
            Updated ``expert_bias`` tensor.
        """
        counts = expert_counts.to(device=self.expert_bias.device, dtype=self.expert_bias.dtype)
        total_assignments = counts.sum()
        if total_assignments <= 0:
            return self.expert_bias

        c_bar = total_assignments / float(self.config.num_experts)
        error = c_bar - counts  # positive -> underloaded expert needs higher bias
        rel_error = error / torch.clamp(c_bar, min=1.0)

        if self.config.bias_deadband > 0.0:
            active_mask = torch.abs(rel_error) > self.config.bias_deadband
            eff_error = torch.where(active_mask, error, torch.zeros_like(error))
            eff_rel_error = torch.where(active_mask, rel_error, torch.zeros_like(rel_error))
        else:
            eff_error = error
            eff_rel_error = rel_error

        rule = self.config.bias_update_rule
        if rule == "sign":
            delta = self.config.bias_gamma * torch.sign(eff_error)
        elif rule == "proportional":
            delta = self.config.bias_kp * eff_rel_error
        else:  # "pi" with leaky anti-windup integration
            self.bias_integral_err.mul_(self.config.bias_integral_decay).add_(eff_rel_error)
            self.bias_integral_err.clamp_(-self.config.bias_clamp, self.config.bias_clamp)
            delta = self.config.bias_kp * eff_rel_error + self.config.bias_ki * self.bias_integral_err

        self.expert_bias.add_(delta)
        if self.config.zero_center_bias:
            self.expert_bias.sub_(self.expert_bias.mean())
        self.expert_bias.clamp_(-self.config.bias_clamp, self.config.bias_clamp)

        # Track exponential moving average of normalized load share (sum = top_k)
        batch_share = counts / (total_assignments / float(self.config.top_k))
        self.ema_expert_load.mul_(0.9).add_(batch_share, alpha=0.1)
        self.update_steps.add_(1)
        return self.expert_bias

    def _compute_scores(self, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute raw gating scores and normalized probability distribution over experts."""
        if self.config.scoring == "sigmoid":
            scores = torch.sigmoid(logits)
            prob_dist = scores / torch.clamp(scores.sum(dim=-1, keepdim=True), min=1e-9)
        else:
            scores = F.softmax(logits, dim=-1)
            prob_dist = scores
        return scores, prob_dist

    def forward(
        self,
        hidden_states: torch.Tensor,
        update_bias: bool | None = None,
    ) -> RouterOutput:
        """Route flattened or batched hidden states to top-K experts.

        Args:
            hidden_states: Tensor of shape ``(B, S, D)`` or ``(T, D)``.
            update_bias: Override whether dynamic bias updates execute on this call.
                Defaults to ``self.training``.
        """
        if hidden_states.dim() == 3:
            x_flat = hidden_states.reshape(-1, hidden_states.shape[-1])
        elif hidden_states.dim() == 2:
            x_flat = hidden_states
        else:
            raise ValueError(f"Expected 2D or 3D hidden_states, got shape {tuple(hidden_states.shape)}")

        num_tokens = x_flat.shape[0]
        if self.training and self.config.jitter_noise > 0.0:
            eps = self.config.jitter_noise
            noise = torch.empty_like(x_flat).uniform_(1.0 - eps, 1.0 + eps)
            x_routed = x_flat * noise
        else:
            x_routed = x_flat

        raw_logits = F.linear(x_routed, self.weight.to(dtype=x_routed.dtype))
        unbiased_scores, prob_dist = self._compute_scores(raw_logits)

        if self.config.balancing_mode == "aux_free":
            selection_scores = unbiased_scores + self.expert_bias.to(dtype=unbiased_scores.dtype).unsqueeze(0)
        else:
            selection_scores = unbiased_scores

        _, topk_indices = torch.topk(selection_scores, k=self.config.top_k, dim=-1)
        # Strictly gather unbiased scores for gradient-clean combination weights
        raw_topk_scores = unbiased_scores.gather(dim=-1, index=topk_indices)

        if self.config.renormalize_topk_weights:
            denom = torch.clamp(raw_topk_scores.sum(dim=-1, keepdim=True), min=1e-9)
            topk_weights = (raw_topk_scores / denom) * self.config.routed_scaling_factor
        else:
            topk_weights = raw_topk_scores * self.config.routed_scaling_factor

        assigned_counts = torch.bincount(topk_indices.reshape(-1), minlength=self.config.num_experts)

        aux_loss_diag, _, _ = compute_switch_aux_loss(
            prob_distribution=prob_dist,
            topk_indices=topk_indices,
            num_experts=self.config.num_experts,
            alpha=self.config.aux_loss_alpha,
        )
        z_loss_diag = compute_router_z_loss(raw_logits, self.config.z_loss_lambda)

        if self.config.balancing_mode == "aux_loss":
            aux_loss = aux_loss_diag
            z_loss = z_loss_diag
        elif self.config.balancing_mode == "aux_free":
            aux_loss = raw_logits.sum() * 0.0
            z_loss = z_loss_diag
        else:
            aux_loss = raw_logits.sum() * 0.0
            z_loss = raw_logits.sum() * 0.0

        dispatch_plan: CapacityDispatchPlan | None = None
        dropped_assignments = 0
        if self.config.capacity_factor is not None:
            dispatch_plan = build_capacity_dispatch_plan(
                topk_indices=topk_indices,
                topk_weights=topk_weights,
                num_experts=self.config.num_experts,
                capacity_factor=self.config.capacity_factor,
            )
            dropped_assignments = dispatch_plan.dropped_assignments

        metrics = compute_load_balance_metrics(
            expert_counts=assigned_counts,
            total_tokens=num_tokens,
            top_k=self.config.top_k,
            dropped_assignments=dropped_assignments,
        )

        should_update_bias = self.training if update_bias is None else update_bias
        if self.config.balancing_mode == "aux_free" and should_update_bias:
            self.update_expert_bias(assigned_counts)

        return RouterOutput(
            topk_indices=topk_indices,
            topk_weights=topk_weights,
            raw_logits=raw_logits,
            unbiased_scores=unbiased_scores,
            selection_scores=selection_scores,
            assigned_counts=assigned_counts,
            aux_loss=aux_loss,
            z_loss=z_loss,
            aux_loss_diagnostic=aux_loss_diag.detach(),
            dispatch_plan=dispatch_plan,
            metrics=metrics,
            bias_snapshot=self.expert_bias.detach().clone(),
        )
