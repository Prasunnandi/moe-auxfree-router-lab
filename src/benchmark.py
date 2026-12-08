"""Reproducible multi-domain MoE benchmark comparing Unbalanced, Aux-Loss, and Aux-Free routing."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.moe_layer import MoELayerConfig, SparseMoELayer

DEFAULT_WORKLOAD_PATH = Path(__file__).resolve().parent.parent / "data" / "domain_routing_workload.json"


@dataclass
class StrategyResult:
    """Aggregated convergence and load-balancing telemetry for one routing strategy."""

    name: str
    balancing_mode: str
    scoring: str
    bias_update_rule: str
    steps: int
    initial_task_loss: float
    final_task_loss: float
    mean_task_loss: float
    initial_max_vio: float
    final_max_vio: float
    mean_max_vio: float
    peak_max_vio: float
    mean_load_cv: float
    mean_jains_fairness: float
    mean_normalized_entropy: float
    mean_drop_rate: float
    dead_expert_events: int
    avg_step_ms: float
    regime_mean_max_vio: dict[str, float]
    trajectory: list[dict[str, Any]]

    def to_dict(self, include_trajectory: bool = False) -> dict[str, Any]:
        data = asdict(self)
        if not include_trajectory:
            data.pop("trajectory", None)
        return data


class DomainMoEBenchmarkNet(nn.Module):
    """Compact residual MoE regressor used to benchmark routing under non-stationary domain skew."""

    def __init__(self, config: MoELayerConfig) -> None:
        super().__init__()
        self.input_proj = nn.Linear(config.model_dim, config.model_dim, bias=False)
        self.norm = nn.LayerNorm(config.model_dim)
        self.moe = SparseMoELayer(config)
        self.head = nn.Linear(config.model_dim, config.model_dim, bias=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Any]:
        h = x + F.gelu(self.input_proj(x))
        moe_out = self.moe(self.norm(h))
        out = self.head(h + moe_out.hidden_states)
        return out, moe_out.aux_loss, moe_out.z_loss, moe_out.router_output


def load_workload_trace(workload_path: Path | str = DEFAULT_WORKLOAD_PATH) -> dict[str, Any]:
    """Load the deterministic domain-skew routing trace fixture."""
    path = Path(workload_path)
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _build_domain_prototypes(num_domains: int, model_dim: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Create deterministic domain centroids and domain-specific linear target matrices."""
    gen = torch.Generator().manual_seed(seed)
    raw = torch.randn((num_domains, model_dim), generator=gen)
    centroids = F.normalize(raw, dim=-1) * 1.6

    # Orthogonal-ish domain projection targets to ensure expert specialization matters
    target_mats = torch.randn((num_domains, model_dim, model_dim), generator=gen) / (model_dim ** 0.5)
    return centroids, target_mats


def _sample_workload_batch(
    record: dict[str, Any],
    centroids: torch.Tensor,
    target_mats: torch.Tensor,
    batch_tokens_override: int | None,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate a deterministic skewed token batch and nonlinear regression targets for a step."""
    step_id = int(record["step_id"])
    gen = torch.Generator().manual_seed(seed + step_id * 97 + 13)
    num_tokens = int(batch_tokens_override or record["batch_tokens"])
    model_dim = centroids.shape[1]

    weights = torch.tensor(record["domain_weights"], dtype=torch.float32)
    weights = weights / weights.sum()
    domain_ids = torch.multinomial(weights, num_samples=num_tokens, replacement=True, generator=gen)

    noise = torch.randn((num_tokens, model_dim), generator=gen) * 0.35
    x = centroids[domain_ids] + noise

    # Nonlinear domain-specific target: silu(x @ W_d) + 0.5 * x
    selected_w = target_mats[domain_ids]  # (T, D, D)
    proj = torch.bmm(x.unsqueeze(1), selected_w).squeeze(1)
    y = F.silu(proj) + 0.5 * x
    return x, y


def run_strategy_benchmark(
    name: str,
    workload: dict[str, Any],
    moe_config: MoELayerConfig,
    max_steps: int | None = None,
    batch_tokens_override: int | None = None,
    lr: float = 3e-3,
    seed: int = 2026,
) -> StrategyResult:
    """Train a DomainMoEBenchmarkNet across workload steps and record load/convergence telemetry."""
    torch.manual_seed(seed)
    records = workload["records"][:max_steps] if max_steps is not None else workload["records"]
    num_domains = len(workload["domains"])
    centroids, target_mats = _build_domain_prototypes(num_domains, moe_config.model_dim, seed=seed + 1000)

    model = DomainMoEBenchmarkNet(moe_config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    trajectory: list[dict[str, Any]] = []
    regime_vios: dict[str, list[float]] = {}
    dead_expert_events = 0
    step_times_ms: list[float] = []

    model.train()
    for record in records:
        x, y = _sample_workload_batch(
            record=record,
            centroids=centroids,
            target_mats=target_mats,
            batch_tokens_override=batch_tokens_override,
            seed=seed,
        )

        t0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        pred, aux_loss, z_loss, router_out = model(x)
        task_loss = F.mse_loss(pred, y)
        total_loss = task_loss + aux_loss + z_loss
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        step_times_ms.append(elapsed_ms)

        m = router_out.metrics
        dead_expert_events += m.dead_experts
        regime = str(record["regime"])
        regime_vios.setdefault(regime, []).append(m.max_vio)

        trajectory.append(
            {
                "step_id": int(record["step_id"]),
                "regime": regime,
                "dominant_domain": record["dominant_domain"],
                "task_loss": round(float(task_loss.item()), 6),
                "aux_loss": round(float(aux_loss.item()), 6),
                "max_vio": m.max_vio,
                "load_cv": m.load_cv,
                "jains_fairness": m.jains_fairness,
                "normalized_entropy": m.normalized_entropy,
                "drop_rate": m.drop_rate,
                "dead_experts": m.dead_experts,
                "bias_l2": round(float(router_out.bias_snapshot.norm().item()), 6),
            }
        )

    n = len(trajectory)
    regime_means = {k: round(sum(v) / len(v), 6) for k, v in regime_vios.items()}

    return StrategyResult(
        name=name,
        balancing_mode=moe_config.balancing_mode,
        scoring=moe_config.scoring,
        bias_update_rule=moe_config.bias_update_rule,
        steps=n,
        initial_task_loss=trajectory[0]["task_loss"],
        final_task_loss=trajectory[-1]["task_loss"],
        mean_task_loss=round(sum(r["task_loss"] for r in trajectory) / n, 6),
        initial_max_vio=trajectory[0]["max_vio"],
        final_max_vio=trajectory[-1]["max_vio"],
        mean_max_vio=round(sum(r["max_vio"] for r in trajectory) / n, 6),
        peak_max_vio=round(max(r["max_vio"] for r in trajectory), 6),
        mean_load_cv=round(sum(r["load_cv"] for r in trajectory) / n, 6),
        mean_jains_fairness=round(sum(r["jains_fairness"] for r in trajectory) / n, 6),
        mean_normalized_entropy=round(sum(r["normalized_entropy"] for r in trajectory) / n, 6),
        mean_drop_rate=round(sum(r["drop_rate"] for r in trajectory) / n, 6),
        dead_expert_events=dead_expert_events,
        avg_step_ms=round(sum(step_times_ms) / n, 3),
        regime_mean_max_vio=regime_means,
        trajectory=trajectory,
    )


def run_benchmark_suite(
    workload_path: Path | str = DEFAULT_WORKLOAD_PATH,
    max_steps: int | None = None,
    batch_tokens_override: int | None = None,
    seed: int = 2026,
) -> list[StrategyResult]:
    """Run standardized comparison across Unbalanced, Aux-Loss, and Aux-Free strategies."""
    workload = load_workload_trace(workload_path)
    cfg_meta = workload["config"]
    num_experts = int(cfg_meta["num_experts"])
    top_k = int(cfg_meta["top_k"])
    model_dim = int(cfg_meta["model_dim"])
    cap_factor = float(cfg_meta["default_capacity_factor"])

    strategies = [
        (
            "unbalanced_sigmoid_top2",
            MoELayerConfig(
                model_dim=model_dim,
                expert_hidden_dim=model_dim * 2,
                num_experts=num_experts,
                top_k=top_k,
                num_shared_experts=1,
                scoring="sigmoid",
                balancing_mode="none",
                capacity_factor=cap_factor,
            ),
        ),
        (
            "aux_loss_softmax_alpha0.01",
            MoELayerConfig(
                model_dim=model_dim,
                expert_hidden_dim=model_dim * 2,
                num_experts=num_experts,
                top_k=top_k,
                num_shared_experts=1,
                scoring="softmax",
                balancing_mode="aux_loss",
                aux_loss_alpha=0.01,
                z_loss_lambda=0.001,
                capacity_factor=cap_factor,
            ),
        ),
        (
            "aux_free_sigmoid_sign_gamma0.01",
            MoELayerConfig(
                model_dim=model_dim,
                expert_hidden_dim=model_dim * 2,
                num_experts=num_experts,
                top_k=top_k,
                num_shared_experts=1,
                scoring="sigmoid",
                balancing_mode="aux_free",
                bias_update_rule="sign",
                bias_gamma=0.01,
                z_loss_lambda=0.001,
                capacity_factor=cap_factor,
            ),
        ),
        (
            "aux_free_sigmoid_pi",
            MoELayerConfig(
                model_dim=model_dim,
                expert_hidden_dim=model_dim * 2,
                num_experts=num_experts,
                top_k=top_k,
                num_shared_experts=1,
                scoring="sigmoid",
                balancing_mode="aux_free",
                bias_update_rule="pi",
                bias_kp=0.03,
                bias_ki=0.008,
                bias_integral_decay=0.70,
                z_loss_lambda=0.001,
                capacity_factor=cap_factor,
            ),
        ),
    ]

    return [
        run_strategy_benchmark(
            name=name,
            workload=workload,
            moe_config=cfg,
            max_steps=max_steps,
            batch_tokens_override=batch_tokens_override,
            seed=seed,
        )
        for name, cfg in strategies
    ]


def main() -> None:
    results = run_benchmark_suite()
    summary = [r.to_dict(include_trajectory=False) for r in results]
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
