"""Load-balancing and routing telemetry metrics for Sparse MoE routers."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Sequence

import torch


@dataclass(frozen=True)
class LoadBalanceMetrics:
    """Quantitative load-balance telemetry across MoE experts for a routed batch."""

    num_experts: int
    total_tokens: int
    top_k: int
    total_assignments: int
    ideal_load: float
    expert_counts: list[int]
    max_vio: float
    min_vio: float
    load_cv: float
    imbalance_ratio: float
    jains_fairness: float
    gini_coefficient: float
    normalized_entropy: float
    dead_experts: int
    dropped_assignments: int
    drop_rate: float

    def to_dict(self) -> dict:
        return asdict(self)


def compute_max_vio(expert_counts: Sequence[float] | torch.Tensor, ideal_load: float | None = None) -> float:
    """Compute DeepSeek-V3 MaxVio = (max_i c_i - c_bar) / c_bar."""
    counts = [float(c) for c in (expert_counts.tolist() if isinstance(expert_counts, torch.Tensor) else expert_counts)]
    if not counts:
        return 0.0
    c_bar = float(ideal_load) if ideal_load is not None else (sum(counts) / len(counts))
    if c_bar <= 0.0:
        return 0.0
    return (max(counts) - c_bar) / c_bar


def compute_jains_fairness(expert_counts: Sequence[float] | torch.Tensor) -> float:
    """Compute Jain's fairness index J in [1/E, 1], where 1.0 indicates exact balance."""
    counts = [float(c) for c in (expert_counts.tolist() if isinstance(expert_counts, torch.Tensor) else expert_counts)]
    e = len(counts)
    if e == 0:
        return 1.0
    total = sum(counts)
    sq_total = sum(c * c for c in counts)
    if sq_total <= 0.0:
        return 1.0
    return (total * total) / (e * sq_total)


def compute_gini_coefficient(expert_counts: Sequence[float] | torch.Tensor) -> float:
    """Compute discrete Gini inequality coefficient in [0, 1 - 1/E], where 0 is uniform."""
    counts = sorted(float(c) for c in (expert_counts.tolist() if isinstance(expert_counts, torch.Tensor) else expert_counts))
    e = len(counts)
    total = sum(counts)
    if e <= 1 or total <= 0.0:
        return 0.0
    weighted_sum = sum((2 * (idx + 1) - e - 1) * val for idx, val in enumerate(counts))
    return weighted_sum / (e * total)


def compute_normalized_entropy(expert_counts: Sequence[float] | torch.Tensor) -> float:
    """Compute Shannon routing entropy normalized by log(E) in [0, 1]."""
    counts = [float(c) for c in (expert_counts.tolist() if isinstance(expert_counts, torch.Tensor) else expert_counts)]
    e = len(counts)
    total = sum(counts)
    if e <= 1 or total <= 0.0:
        return 1.0 if e == 1 and total > 0.0 else 0.0
    entropy = 0.0
    for c in counts:
        if c > 0.0:
            p = c / total
            entropy -= p * math.log(p)
    return entropy / math.log(e)


def compute_load_balance_metrics(
    expert_counts: torch.Tensor | Sequence[int | float],
    total_tokens: int,
    top_k: int,
    dropped_assignments: int = 0,
) -> LoadBalanceMetrics:
    """Compute the full suite of MoE load-balancing metrics for one batch."""
    if isinstance(expert_counts, torch.Tensor):
        counts = [int(round(v)) for v in expert_counts.detach().cpu().tolist()]
    else:
        counts = [int(round(v)) for v in expert_counts]

    num_experts = len(counts)
    total_assignments = int(total_tokens * top_k)
    ideal_load = (total_assignments / num_experts) if num_experts > 0 else 0.0

    if num_experts == 0 or total_assignments == 0:
        return LoadBalanceMetrics(
            num_experts=num_experts,
            total_tokens=total_tokens,
            top_k=top_k,
            total_assignments=total_assignments,
            ideal_load=ideal_load,
            expert_counts=counts,
            max_vio=0.0,
            min_vio=0.0,
            load_cv=0.0,
            imbalance_ratio=1.0,
            jains_fairness=1.0,
            gini_coefficient=0.0,
            normalized_entropy=0.0,
            dead_experts=num_experts,
            dropped_assignments=dropped_assignments,
            drop_rate=0.0,
        )

    mean_c = sum(counts) / num_experts
    var_c = sum((c - mean_c) ** 2 for c in counts) / num_experts
    std_c = math.sqrt(var_c)

    max_vio = (max(counts) - ideal_load) / ideal_load if ideal_load > 0 else 0.0
    min_vio = (ideal_load - min(counts)) / ideal_load if ideal_load > 0 else 0.0
    load_cv = (std_c / mean_c) if mean_c > 0 else 0.0
    imbalance_ratio = (max(counts) / ideal_load) if ideal_load > 0 else 1.0
    dead_experts = sum(1 for c in counts if c == 0)
    drop_rate = dropped_assignments / total_assignments if total_assignments > 0 else 0.0

    return LoadBalanceMetrics(
        num_experts=num_experts,
        total_tokens=total_tokens,
        top_k=top_k,
        total_assignments=total_assignments,
        ideal_load=round(ideal_load, 6),
        expert_counts=counts,
        max_vio=round(max_vio, 6),
        min_vio=round(min_vio, 6),
        load_cv=round(load_cv, 6),
        imbalance_ratio=round(imbalance_ratio, 6),
        jains_fairness=round(compute_jains_fairness(counts), 6),
        gini_coefficient=round(compute_gini_coefficient(counts), 6),
        normalized_entropy=round(compute_normalized_entropy(counts), 6),
        dead_experts=dead_experts,
        dropped_assignments=int(dropped_assignments),
        drop_rate=round(drop_rate, 6),
    )
