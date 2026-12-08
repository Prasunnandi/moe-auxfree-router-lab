"""Sparse Mixture-of-Experts Routing & Auxiliary-Loss-Free Load Balancer."""

from src.metrics import (
    LoadBalanceMetrics,
    compute_gini_coefficient,
    compute_jains_fairness,
    compute_load_balance_metrics,
    compute_max_vio,
    compute_normalized_entropy,
)
from src.moe_layer import (
    MoELayerConfig,
    MoEOutput,
    MoETransformerBlock,
    RMSNorm,
    SparseMoELayer,
    SwiGLUExpert,
)
from src.router import (
    AuxLossStats,
    CapacityDispatchPlan,
    RouterConfig,
    RouterOutput,
    TopKRouter,
    build_capacity_dispatch_plan,
    compute_router_z_loss,
    compute_switch_aux_loss,
)

__all__ = [
    "AuxLossStats",
    "CapacityDispatchPlan",
    "LoadBalanceMetrics",
    "MoELayerConfig",
    "MoEOutput",
    "MoETransformerBlock",
    "RMSNorm",
    "RouterConfig",
    "RouterOutput",
    "SparseMoELayer",
    "SwiGLUExpert",
    "TopKRouter",
    "build_capacity_dispatch_plan",
    "compute_gini_coefficient",
    "compute_jains_fairness",
    "compute_load_balance_metrics",
    "compute_max_vio",
    "compute_normalized_entropy",
    "compute_router_z_loss",
    "compute_switch_aux_loss",
]
