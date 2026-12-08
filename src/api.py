"""FastAPI telemetry and interactive simulation service for Sparse MoE routing."""

from __future__ import annotations

from typing import Literal

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.benchmark import DEFAULT_WORKLOAD_PATH, load_workload_trace, run_benchmark_suite
from src.router import RouterConfig, TopKRouter

app = FastAPI(
    title="MoE Aux-Free Router Lab API",
    description="PyTorch Top-K Sparse Mixture-of-Experts routing, capacity planning, and Auxiliary-Loss-Free bias load balancing.",
    version="1.0.0",
)


class RouteRequest(BaseModel):
    tokens: list[list[float]] = Field(..., min_length=1, description="2D batch of token embeddings [T, D]")
    num_experts: int = Field(8, ge=1, le=256)
    top_k: int = Field(2, ge=1, le=32)
    scoring: Literal["sigmoid", "softmax"] = "sigmoid"
    balancing_mode: Literal["aux_free", "aux_loss", "none"] = "aux_free"
    bias_update_rule: Literal["sign", "proportional", "pi"] = "sign"
    bias_gamma: float = Field(0.01, ge=0.0, le=2.0)
    aux_loss_alpha: float = Field(0.01, ge=0.0)
    capacity_factor: float | None = Field(1.25, gt=0.0)
    expert_bias: list[float] | None = None
    update_bias: bool = True
    seed: int = 42


class SimulateRequest(BaseModel):
    steps: int = Field(30, ge=1, le=200)
    batch_tokens: int = Field(128, ge=8, le=2048)
    model_dim: int = Field(32, ge=4, le=512)
    num_experts: int = Field(8, ge=2, le=64)
    top_k: int = Field(2, ge=1, le=16)
    scoring: Literal["sigmoid", "softmax"] = "sigmoid"
    balancing_mode: Literal["aux_free", "aux_loss", "none"] = "aux_free"
    bias_update_rule: Literal["sign", "proportional", "pi"] = "sign"
    bias_gamma: float = Field(0.02, ge=0.0, le=1.0)
    skew_concentration: float = Field(2.5, ge=0.0, le=10.0)
    capacity_factor: float | None = Field(1.25, gt=0.0)
    seed: int = 42


@app.get("/health")
def health_check() -> dict:
    workload = load_workload_trace(DEFAULT_WORKLOAD_PATH)
    return {
        "status": "ok",
        "torch_version": torch.__version__,
        "default_workload_records": len(workload["records"]),
        "supported_modes": ["aux_free", "aux_loss", "none"],
        "supported_bias_rules": ["sign", "proportional", "pi"],
    }


@app.post("/route")
def route_tokens(req: RouteRequest) -> dict:
    if req.top_k > req.num_experts:
        raise HTTPException(status_code=422, detail="top_k cannot exceed num_experts")

    dims = {len(row) for row in req.tokens}
    if len(dims) != 1 or next(iter(dims)) <= 0:
        raise HTTPException(status_code=422, detail="All token vectors must share the same positive dimension")
    model_dim = next(iter(dims))

    if req.expert_bias is not None and len(req.expert_bias) != req.num_experts:
        raise HTTPException(status_code=422, detail="expert_bias length must equal num_experts")

    torch.manual_seed(req.seed)
    cfg = RouterConfig(
        model_dim=model_dim,
        num_experts=req.num_experts,
        top_k=req.top_k,
        scoring=req.scoring,
        balancing_mode=req.balancing_mode,
        bias_update_rule=req.bias_update_rule,
        bias_gamma=req.bias_gamma,
        aux_loss_alpha=req.aux_loss_alpha,
        capacity_factor=req.capacity_factor,
    )
    router = TopKRouter(cfg)
    if req.expert_bias is not None:
        with torch.no_grad():
            router.expert_bias.copy_(torch.tensor(req.expert_bias, dtype=torch.float32))

    x = torch.tensor(req.tokens, dtype=torch.float32)
    out = router(x, update_bias=req.update_bias)

    return {
        "topk_indices": out.topk_indices.tolist(),
        "topk_weights": [[round(v, 6) for v in row] for row in out.topk_weights.tolist()],
        "updated_bias": [round(v, 6) for v in router.expert_bias.tolist()],
        "aux_loss": round(float(out.aux_loss.item()), 6),
        "aux_loss_diagnostic": round(float(out.aux_loss_diagnostic.item()), 6),
        "z_loss": round(float(out.z_loss.item()), 6),
        "capacity": out.dispatch_plan.capacity if out.dispatch_plan is not None else None,
        "metrics": out.metrics.to_dict(),
    }


@app.post("/simulate")
def simulate_convergence(req: SimulateRequest) -> dict:
    if req.top_k > req.num_experts:
        raise HTTPException(status_code=422, detail="top_k cannot exceed num_experts")

    torch.manual_seed(req.seed)
    cfg = RouterConfig(
        model_dim=req.model_dim,
        num_experts=req.num_experts,
        top_k=req.top_k,
        scoring=req.scoring,
        balancing_mode=req.balancing_mode,
        bias_update_rule=req.bias_update_rule,
        bias_gamma=req.bias_gamma,
        capacity_factor=req.capacity_factor,
    )
    router = TopKRouter(cfg)
    router.train()

    # Construct an intentionally skewed token generator clustered near expert 0 and expert 1
    with torch.no_grad():
        hot_direction = torch.nn.functional.normalize(router.weight[0] + 0.5 * router.weight[1], dim=0)

    trajectory = []
    gen = torch.Generator().manual_seed(req.seed + 7)
    for step in range(req.steps):
        noise = torch.randn((req.batch_tokens, req.model_dim), generator=gen) * 0.45
        tokens = noise + req.skew_concentration * hot_direction.unsqueeze(0)
        out = router(tokens, update_bias=(req.balancing_mode == "aux_free"))
        trajectory.append(
            {
                "step": step,
                "max_vio": out.metrics.max_vio,
                "load_cv": out.metrics.load_cv,
                "jains_fairness": out.metrics.jains_fairness,
                "drop_rate": out.metrics.drop_rate,
                "dead_experts": out.metrics.dead_experts,
                "bias_l2": round(float(router.expert_bias.norm().item()), 6),
            }
        )

    return {
        "config": req.model_dump(),
        "summary": {
            "initial_max_vio": trajectory[0]["max_vio"],
            "final_max_vio": trajectory[-1]["max_vio"],
            "mean_max_vio": round(sum(t["max_vio"] for t in trajectory) / len(trajectory), 6),
            "final_jains_fairness": trajectory[-1]["jains_fairness"],
            "final_drop_rate": trajectory[-1]["drop_rate"],
        },
        "trajectory": trajectory,
    }


@app.get("/benchmark/workload")
def run_default_workload_benchmark(max_steps: int = 32, batch_tokens: int = 128) -> dict:
    if not (1 <= max_steps <= 64):
        raise HTTPException(status_code=422, detail="max_steps must be between 1 and 64")
    if not (16 <= batch_tokens <= 1024):
        raise HTTPException(status_code=422, detail="batch_tokens must be between 16 and 1024")
    results = run_benchmark_suite(max_steps=max_steps, batch_tokens_override=batch_tokens)
    return {
        "max_steps": max_steps,
        "batch_tokens": batch_tokens,
        "strategies": [r.to_dict(include_trajectory=False) for r in results],
    }
