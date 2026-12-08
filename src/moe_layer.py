"""Sparse Mixture-of-Experts Layer with SwiGLU Experts, Shared Experts, and Capacity/Dropless Dispatch."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.router import RouterConfig, RouterOutput, TopKRouter


@dataclass
class MoELayerConfig:
    """Configuration for SparseMoELayer."""

    model_dim: int = 64
    expert_hidden_dim: int = 128
    num_experts: int = 8
    top_k: int = 2
    num_shared_experts: int = 1
    shared_hidden_dim: int | None = None
    scoring: str = "sigmoid"
    balancing_mode: str = "aux_free"
    bias_update_rule: str = "sign"
    bias_gamma: float = 0.01
    bias_kp: float = 0.03
    bias_ki: float = 0.008
    bias_integral_decay: float = 0.70
    aux_loss_alpha: float = 0.01
    z_loss_lambda: float = 0.001
    capacity_factor: float | None = 1.25
    routed_scaling_factor: float = 1.0
    renormalize_topk_weights: bool = True

    def to_router_config(self) -> RouterConfig:
        return RouterConfig(
            model_dim=self.model_dim,
            num_experts=self.num_experts,
            top_k=self.top_k,
            scoring=self.scoring,  # type: ignore[arg-type]
            balancing_mode=self.balancing_mode,  # type: ignore[arg-type]
            bias_update_rule=self.bias_update_rule,  # type: ignore[arg-type]
            bias_gamma=self.bias_gamma,
            bias_kp=self.bias_kp,
            bias_ki=self.bias_ki,
            bias_integral_decay=self.bias_integral_decay,
            aux_loss_alpha=self.aux_loss_alpha,
            z_loss_lambda=self.z_loss_lambda,
            capacity_factor=self.capacity_factor,
            routed_scaling_factor=self.routed_scaling_factor,
            renormalize_topk_weights=self.renormalize_topk_weights,
        )


@dataclass
class MoEOutput:
    """Output container returned by SparseMoELayer."""

    hidden_states: torch.Tensor
    aux_loss: torch.Tensor
    z_loss: torch.Tensor
    router_output: RouterOutput


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class SwiGLUExpert(nn.Module):
    """Gated linear unit expert: W_down(SiLU(W_gate(x)) * W_up(x))."""

    def __init__(self, model_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(model_dim, hidden_dim, bias=False)
        self.w_up = nn.Linear(model_dim, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, model_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class SparseMoELayer(nn.Module):
    """Sparse Mixture-of-Experts FFN supporting optional shared experts and capacity dispatch."""

    def __init__(self, config: MoELayerConfig) -> None:
        super().__init__()
        self.config = config
        self.router = TopKRouter(config.to_router_config())
        self.experts = nn.ModuleList(
            [SwiGLUExpert(config.model_dim, config.expert_hidden_dim) for _ in range(config.num_experts)]
        )
        if config.num_shared_experts > 0:
            shared_dim = config.shared_hidden_dim or (config.expert_hidden_dim * config.num_shared_experts)
            self.shared_expert: SwiGLUExpert | None = SwiGLUExpert(config.model_dim, shared_dim)
        else:
            self.shared_expert = None

    def _dispatch_with_capacity(self, x_flat: torch.Tensor, router_out: RouterOutput) -> torch.Tensor:
        """Capacity-bounded dispatch using dense (E, C, D) padded slot buffers."""
        plan = router_out.dispatch_plan
        assert plan is not None
        num_tokens, model_dim = x_flat.shape
        num_experts = self.config.num_experts
        capacity = plan.capacity

        padded_inputs = x_flat.new_zeros((num_experts, capacity, model_dim))
        if plan.kept_token_indices.numel() > 0:
            padded_inputs[plan.kept_expert_indices, plan.kept_slot_indices] = x_flat[plan.kept_token_indices]

        padded_outputs = x_flat.new_zeros((num_experts, capacity, model_dim))
        for expert_id, expert_fn in enumerate(self.experts):
            active_slots = int(plan.realized_counts[expert_id].item())
            if active_slots > 0:
                padded_outputs[expert_id, :active_slots] = expert_fn(padded_inputs[expert_id, :active_slots])

        routed_out = x_flat.new_zeros((num_tokens, model_dim))
        if plan.kept_token_indices.numel() > 0:
            expert_contributions = padded_outputs[plan.kept_expert_indices, plan.kept_slot_indices]
            weighted = expert_contributions * plan.kept_weights.unsqueeze(-1).to(dtype=x_flat.dtype)
            routed_out.index_add_(0, plan.kept_token_indices, weighted)

        return routed_out

    def _dispatch_dropless(self, x_flat: torch.Tensor, router_out: RouterOutput) -> torch.Tensor:
        """Unbounded sparse dispatch without token dropping."""
        num_tokens, model_dim = x_flat.shape
        routed_out = x_flat.new_zeros((num_tokens, model_dim))

        for expert_id, expert_fn in enumerate(self.experts):
            token_idx, choice_idx = torch.where(router_out.topk_indices == expert_id)
            if token_idx.numel() == 0:
                continue
            expert_in = x_flat[token_idx]
            expert_out = expert_fn(expert_in)
            weights = router_out.topk_weights[token_idx, choice_idx].unsqueeze(-1).to(dtype=x_flat.dtype)
            routed_out.index_add_(0, token_idx, expert_out * weights)

        return routed_out

    def forward(
        self,
        hidden_states: torch.Tensor,
        update_bias: bool | None = None,
    ) -> MoEOutput:
        """Forward pass supporting 2D ``(T, D)`` or 3D ``(B, S, D)`` tensors."""
        orig_shape = hidden_states.shape
        x_flat = hidden_states.reshape(-1, orig_shape[-1])

        router_out = self.router(x_flat, update_bias=update_bias)
        if router_out.dispatch_plan is not None:
            routed_out = self._dispatch_with_capacity(x_flat, router_out)
        else:
            routed_out = self._dispatch_dropless(x_flat, router_out)

        if self.shared_expert is not None:
            combined = routed_out + self.shared_expert(x_flat)
        else:
            combined = routed_out

        return MoEOutput(
            hidden_states=combined.reshape(orig_shape),
            aux_loss=router_out.aux_loss,
            z_loss=router_out.z_loss,
            router_output=router_out,
        )


class MoETransformerBlock(nn.Module):
    """Pre-norm residual Transformer block pairing lightweight causal token mixing with SparseMoELayer."""

    def __init__(self, config: MoELayerConfig, num_heads: int = 4) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(config.model_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=config.model_dim,
            num_heads=num_heads,
            batch_first=True,
            bias=False,
        )
        self.moe_norm = RMSNorm(config.model_dim)
        self.moe = SparseMoELayer(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        update_bias: bool | None = None,
    ) -> MoEOutput:
        normed = self.attn_norm(hidden_states)
        seq_len = hidden_states.shape[1]
        causal_mask = torch.triu(
            torch.full((seq_len, seq_len), float("-inf"), device=hidden_states.device, dtype=hidden_states.dtype),
            diagonal=1,
        )
        attn_out, _ = self.attn(normed, normed, normed, attn_mask=causal_mask, need_weights=False)
        h = hidden_states + attn_out

        moe_out = self.moe(self.moe_norm(h), update_bias=update_bias)
        return MoEOutput(
            hidden_states=h + moe_out.hidden_states,
            aux_loss=moe_out.aux_loss,
            z_loss=moe_out.z_loss,
            router_output=moe_out.router_output,
        )
