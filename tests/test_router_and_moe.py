"""Comprehensive unit and integration tests for Sparse MoE Aux-Free Routing Lab."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.api import app
from src.benchmark import DEFAULT_WORKLOAD_PATH, load_workload_trace, run_benchmark_suite
from src.metrics import (
    compute_gini_coefficient,
    compute_jains_fairness,
    compute_load_balance_metrics,
    compute_max_vio,
    compute_normalized_entropy,
)
from src.moe_layer import MoELayerConfig, MoETransformerBlock, SparseMoELayer
from src.router import (
    RouterConfig,
    TopKRouter,
    build_capacity_dispatch_plan,
    compute_router_z_loss,
    compute_switch_aux_loss,
)


class TestLoadBalanceMetrics(unittest.TestCase):
    def test_exact_uniform_metrics(self) -> None:
        m = compute_load_balance_metrics([32, 32, 32, 32], total_tokens=64, top_k=2, dropped_assignments=0)
        self.assertAlmostEqual(m.max_vio, 0.0, places=6)
        self.assertAlmostEqual(m.min_vio, 0.0, places=6)
        self.assertAlmostEqual(m.load_cv, 0.0, places=6)
        self.assertAlmostEqual(m.imbalance_ratio, 1.0, places=6)
        self.assertAlmostEqual(m.jains_fairness, 1.0, places=6)
        self.assertAlmostEqual(m.gini_coefficient, 0.0, places=6)
        self.assertAlmostEqual(m.normalized_entropy, 1.0, places=6)
        self.assertEqual(m.dead_experts, 0)
        self.assertEqual(m.drop_rate, 0.0)

    def test_complete_expert_collapse(self) -> None:
        counts = [128, 0, 0, 0]
        m = compute_load_balance_metrics(counts, total_tokens=64, top_k=2, dropped_assignments=96)
        self.assertAlmostEqual(m.max_vio, 3.0, places=6)
        self.assertAlmostEqual(m.min_vio, 1.0, places=6)
        self.assertAlmostEqual(m.jains_fairness, 0.25, places=6)
        self.assertAlmostEqual(m.gini_coefficient, 0.75, places=6)
        self.assertAlmostEqual(m.normalized_entropy, 0.0, places=6)
        self.assertEqual(m.dead_experts, 3)
        self.assertAlmostEqual(m.drop_rate, 0.75, places=6)

    def test_scalar_metric_helpers(self) -> None:
        self.assertAlmostEqual(compute_max_vio([10, 10, 10, 30]), 1.0, places=6)
        self.assertAlmostEqual(compute_jains_fairness([10, 10, 10, 10]), 1.0, places=6)
        self.assertAlmostEqual(compute_gini_coefficient([10, 10, 10, 10]), 0.0, places=6)
        self.assertAlmostEqual(compute_normalized_entropy([10, 10, 10, 10]), 1.0, places=6)


class TestAuxAndZLoss(unittest.TestCase):
    def test_switch_aux_loss_equals_alpha_at_uniform_routing(self) -> None:
        num_experts = 8
        top_k = 2
        num_tokens = 64
        alpha = 0.025

        probs = torch.full((num_tokens, num_experts), 1.0 / num_experts, requires_grad=True)
        # Construct perfectly balanced top-2 assignments
        indices = torch.tensor(
            [[(t * top_k + k) % num_experts for k in range(top_k)] for t in range(num_tokens)],
            dtype=torch.long,
        )
        loss, f_i, p_i = compute_switch_aux_loss(probs, indices, num_experts=num_experts, alpha=alpha)
        self.assertAlmostEqual(float(loss.item()), alpha, places=6)
        self.assertTrue(torch.allclose(f_i, torch.full((num_experts,), 1.0 / num_experts)))
        self.assertTrue(torch.allclose(p_i, torch.full((num_experts,), 1.0 / num_experts)))

        loss.backward()
        self.assertIsNotNone(probs.grad)
        self.assertGreater(float(probs.grad.abs().sum().item()), 0.0)

    def test_router_z_loss_scaling(self) -> None:
        logits = torch.zeros((16, 8), requires_grad=True)
        z_loss = compute_router_z_loss(logits, z_loss_lambda=0.01)
        expected = 0.01 * (math.log(8.0) ** 2)
        self.assertAlmostEqual(float(z_loss.item()), expected, places=6)
        z_loss.backward()
        self.assertIsNotNone(logits.grad)


class TestAuxFreeRouterInvariants(unittest.TestCase):
    def test_bias_does_not_contaminate_unbiased_gating_weights(self) -> None:
        torch.manual_seed(7)
        cfg = RouterConfig(
            model_dim=16,
            num_experts=8,
            top_k=2,
            scoring="sigmoid",
            balancing_mode="aux_free",
            capacity_factor=None,
        )
        router = TopKRouter(cfg)
        router.eval()

        # Construct a token that strongly prefers experts 2 and 5
        with torch.no_grad():
            x = (2.0 * router.weight[2] + 1.5 * router.weight[5]).unsqueeze(0)

        out_neutral = router(x, update_bias=False)

        # Apply small bias perturbation that preserves the same top-2 selection (2, 5)
        with torch.no_grad():
            router.expert_bias.copy_(torch.tensor([0.0, 0.0, 0.03, 0.0, 0.0, 0.02, -0.02, -0.03]))
        out_biased = router(x, update_bias=False)

        self.assertEqual(out_neutral.topk_indices.tolist(), out_biased.topk_indices.tolist())
        self.assertTrue(
            torch.allclose(out_neutral.topk_weights, out_biased.topk_weights, atol=1e-6, rtol=1e-6),
            "Dynamic bias must affect discrete expert selection ONLY, never combining weights.",
        )

    def test_zero_centering_and_gradient_isolation(self) -> None:
        torch.manual_seed(11)
        cfg = RouterConfig(
            model_dim=16,
            num_experts=8,
            top_k=2,
            scoring="sigmoid",
            balancing_mode="aux_free",
            bias_update_rule="sign",
            bias_gamma=0.05,
            bias_clamp=0.5,
            zero_center_bias=True,
        )
        router = TopKRouter(cfg)
        self.assertFalse(router.expert_bias.requires_grad)

        x = torch.randn((32, 16))
        out = router(x, update_bias=True)
        self.assertAlmostEqual(float(out.aux_loss.item()), 0.0, places=7)
        self.assertAlmostEqual(float(router.expert_bias.mean().item()), 0.0, places=6)
        self.assertLessEqual(float(router.expert_bias.abs().max().item()), 0.5 + 1e-6)

        # Verify gradients still flow through unbiased topk_weights into router.weight
        loss = (out.topk_weights ** 2).sum() + out.z_loss
        loss.backward()
        self.assertIsNotNone(router.weight.grad)
        self.assertGreater(float(router.weight.grad.abs().sum().item()), 0.0)


class TestAuxFreeConvergence(unittest.TestCase):
    def _run_skewed_convergence(self, rule: str) -> tuple[float, float, float, float, int]:
        torch.manual_seed(123)
        cfg = RouterConfig(
            model_dim=32,
            num_experts=8,
            top_k=2,
            scoring="sigmoid",
            balancing_mode="aux_free",
            bias_update_rule=rule,  # type: ignore[arg-type]
            bias_gamma=0.01,
            bias_kp=0.03,
            bias_ki=0.008,
            bias_integral_decay=0.70,
            bias_deadband=0.04,
            capacity_factor=1.25,
        )
        router = TopKRouter(cfg)
        router.train()
        with torch.no_grad():
            hot_vec = F.normalize(router.weight[0] + 0.6 * router.weight[1], dim=0)

        gen = torch.Generator().manual_seed(999)
        vios = []
        last_metrics = None
        for _ in range(55):
            batch = torch.randn((256, 32), generator=gen) * 0.4 + 2.6 * hot_vec.unsqueeze(0)
            out = router(batch, update_bias=True)
            vios.append(out.metrics.max_vio)
            last_metrics = out.metrics

        assert last_metrics is not None
        tail_mean = sum(vios[-15:]) / 15.0
        return vios[0], tail_mean, last_metrics.max_vio, last_metrics.jains_fairness, last_metrics.dead_experts

    def test_sign_rule_converges_under_severe_skew(self) -> None:
        first_vio, tail_mean, final_vio, jains, dead = self._run_skewed_convergence("sign")
        self.assertGreater(first_vio, 1.5)
        self.assertLess(tail_mean, 0.30)
        self.assertLess(final_vio, 0.35)
        self.assertGreater(jains, 0.96)
        self.assertEqual(dead, 0)

    def test_pi_rule_converges_under_severe_skew(self) -> None:
        first_vio, tail_mean, final_vio, jains, dead = self._run_skewed_convergence("pi")
        self.assertGreater(first_vio, 1.5)
        self.assertLess(tail_mean, 0.30)
        self.assertLess(final_vio, 0.35)
        self.assertGreater(jains, 0.96)
        self.assertEqual(dead, 0)


class TestCapacityDispatchAndMoELayer(unittest.TestCase):
    def test_rank_prioritized_capacity_plan_enforces_budget(self) -> None:
        # T=16, K=2, E=8, capacity_factor=1.0 -> capacity = 4 slots per expert
        topk_indices = torch.tensor([[0, 1] for _ in range(16)], dtype=torch.long)
        topk_weights = torch.full((16, 2), 0.5, dtype=torch.float32)

        plan = build_capacity_dispatch_plan(topk_indices, topk_weights, num_experts=8, capacity_factor=1.0)
        self.assertEqual(plan.capacity, 4)
        self.assertEqual(int(plan.realized_counts[0].item()), 4)
        self.assertEqual(int(plan.realized_counts[1].item()), 4)
        self.assertEqual(int(plan.realized_counts[2:].sum().item()), 0)
        self.assertEqual(plan.dropped_assignments, 24)
        # First 4 tokens keep both assignments; remaining 12 tokens drop both
        self.assertFalse(bool(plan.dropped_mask[:4].any().item()))
        self.assertTrue(bool(plan.dropped_mask[4:].all().item()))

    def test_sparse_moe_layer_capacity_and_dropless_backward(self) -> None:
        torch.manual_seed(42)
        for cap_factor in (1.25, None):
            for num_shared in (0, 1):
                cfg = MoELayerConfig(
                    model_dim=32,
                    expert_hidden_dim=64,
                    num_experts=4,
                    top_k=2,
                    num_shared_experts=num_shared,
                    scoring="sigmoid",
                    balancing_mode="aux_free",
                    capacity_factor=cap_factor,
                )
                block = MoETransformerBlock(cfg, num_heads=4)
                x = torch.randn((3, 12, 32), requires_grad=True)
                out = block(x)
                self.assertEqual(out.hidden_states.shape, (3, 12, 32))
                self.assertFalse(torch.isnan(out.hidden_states).any())

                loss = out.hidden_states.pow(2).mean() + out.aux_loss + out.z_loss
                loss.backward()
                self.assertIsNotNone(x.grad)
                self.assertFalse(torch.isnan(x.grad).any())


class TestWorkloadBenchmark(unittest.TestCase):
    def test_workload_json_schema_and_weights(self) -> None:
        workload = load_workload_trace(DEFAULT_WORKLOAD_PATH)
        self.assertEqual(len(workload["domains"]), 8)
        self.assertEqual(len(workload["records"]), 64)
        for rec in workload["records"]:
            self.assertEqual(len(rec["domain_weights"]), 8)
            self.assertAlmostEqual(sum(rec["domain_weights"]), 1.0, places=5)

    def test_benchmark_suite_aux_free_beats_unbalanced(self) -> None:
        results = run_benchmark_suite(max_steps=24, batch_tokens_override=64, seed=2026)
        by_name = {r.name: r for r in results}

        unbal = by_name["unbalanced_sigmoid_top2"]
        aux_free_sign = by_name["aux_free_sigmoid_sign_gamma0.01"]
        aux_free_pi = by_name["aux_free_sigmoid_pi"]

        self.assertLess(aux_free_sign.mean_max_vio, unbal.mean_max_vio)
        self.assertLess(aux_free_pi.mean_max_vio, unbal.mean_max_vio)
        self.assertGreater(aux_free_sign.mean_jains_fairness, unbal.mean_jains_fairness)
        self.assertLess(aux_free_sign.final_task_loss, aux_free_sign.initial_task_loss)


class TestFastAPIService(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app)

    def test_health_endpoint(self) -> None:
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["default_workload_records"], 64)

    def test_route_endpoint_and_validation(self) -> None:
        tokens = [[0.1 * ((i + j) % 7 - 3) for j in range(16)] for i in range(16)]
        resp = self.client.post(
            "/route",
            json={
                "tokens": tokens,
                "num_experts": 4,
                "top_k": 2,
                "scoring": "sigmoid",
                "balancing_mode": "aux_free",
                "bias_gamma": 0.02,
            },
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(len(data["topk_indices"]), 16)
        self.assertEqual(len(data["updated_bias"]), 4)
        self.assertAlmostEqual(sum(data["updated_bias"]), 0.0, places=4)

        bad_resp = self.client.post("/route", json={"tokens": tokens, "num_experts": 2, "top_k": 4})
        self.assertEqual(bad_resp.status_code, 422)

    def test_simulate_endpoint_shows_convergence(self) -> None:
        resp = self.client.post(
            "/simulate",
            json={
                "steps": 50,
                "batch_tokens": 256,
                "model_dim": 24,
                "num_experts": 8,
                "top_k": 2,
                "balancing_mode": "aux_free",
                "bias_update_rule": "sign",
                "bias_gamma": 0.012,
                "skew_concentration": 2.5,
            },
        )
        self.assertEqual(resp.status_code, 200)
        summary = resp.json()["summary"]
        self.assertLess(summary["final_max_vio"], summary["initial_max_vio"])
        self.assertLess(summary["final_max_vio"], 0.4)

    def test_benchmark_endpoint(self) -> None:
        resp = self.client.get("/benchmark/workload?max_steps=8&batch_tokens=64")
        self.assertEqual(resp.status_code, 200)
        strategies = resp.json()["strategies"]
        self.assertEqual(len(strategies), 4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
