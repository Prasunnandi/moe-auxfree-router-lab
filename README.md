# `moe-auxfree-router-lab`

[![Python 3.13](https://img.shields.io/badge/Python-3.13-blue.svg)](#quickstart)
[![PyTorch 2.x](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](#architecture)
[![FastAPI](https://img.shields.io/badge/FastAPI-Service-009688.svg)](#fastapi-service)
[![Tests](https://img.shields.io/badge/Tests-17%20Passing-22c55e.svg)](#verification)

**Sparse Mixture-of-Experts (MoE) Routing & Auxiliary-Loss-Free Load Balancer** implemented in pure PyTorch (`TopKRouter`, `SparseMoELayer` with SwiGLU + Shared Experts, rank-prioritized Capacity Dispatcher, Multi-Domain Benchmark Harness, and FastAPI Telemetry API).

Designed around DeepSeek-V3's **Auxiliary-Loss-Free Load Balancing** paradigm and benchmarked head-to-head against classic Switch/GShard auxiliary loss and unbalanced Top-2 routing under non-stationary domain skew.

---

## Architecture

```
                     Hidden States X in R^(T x D)
                     /                          \
                    v                            v
       [ Shared SwiGLU Expert ]          [ TopKRouter (W_g in R^(E x D)) ]
       (always-active path)               |-> Unbiased scores: s = sigma(X W_g^T)
                    |                     |-> Biased selection: s' = s + b_no_grad
                    |                     |-> Discrete Top-K indices T_t
                    |                     |-> Unbiased weights: g = norm(s[T_t])
                    |                                |
                    |                                v
                    |               [ Rank-Prioritized Capacity Planner ]
                    |                k=0 slots before k=1 slots in (E, C, D)
                    |                                |
                    |                                v
                    |               [ Routed SwiGLU Experts 0..E-1 ]
                     \                              /
                      +------------> (+) <---------+
                                      |
                                      v
                        Output Hidden States Y in R^(T x D)

   Outside Autograd (torch.no_grad):
     Assigned counts c_i  --->  e_i = c_bar - c_i  --->  Update b_i (Sign / P / Leaky-PI)
                                                          + Zero-Centering (b <- b - mean(b))
```

### Key Engineering Principles

1. **Gradient-Clean Bias Isolation**: The learnable bias vector $\mathbf{b} \in \mathbb{R}^E$ is stored as a non-differentiable PyTorch buffer (`requires_grad=False`) and added **strictly** to discrete selection logits ($s'_{t,i} = s_{t,i} + b_i$). Combination weights $g_{t,i}$ are gathered solely from **unbiased** affinities $s_{t,i}$, preventing load-balancing penalties from interfering with representation learning.
2. **Rank-Prioritized Vectorized Capacity Dispatch**: In `build_capacity_dispatch_plan`, assignments are flattened in rank-major order (all primary choices $k=0$ before secondary choices $k=1$), ensuring secondary token allocations never evict primary expert slots under buffer pressure.
3. **Zero-Centered Dynamic Controllers**: Supports canonical DeepSeek-V3 bang-bang `sign` updates, `proportional` updates, and a critically damped **leaky PI controller** (`bias_integral_decay`) with configurable deadband to eliminate limit-cycle chattering and integral windup across sudden domain shifts.

---

## Mathematical Formulation

### 1. Unbiased Gating vs. Biased Top-$K$ Selection

Given token vector $\mathbf{x}_t \in \mathbb{R}^D$ and expert centroids $\{\mathbf{w}_i\}_{i=1}^E$:

$$s_{t,i} = \begin{cases} \sigma(\mathbf{x}_t^\top \mathbf{w}_i), & \text{scoring = sigmoid} \\ \dfrac{\exp(\mathbf{x}_t^\top \mathbf{w}_i)}{\sum_{j=1}^E \exp(\mathbf{x}_t^\top \mathbf{w}_j)}, & \text{scoring = softmax} \end{cases}$$

Expert selection uses the biased score $s'_{t,i} = s_{t,i} + b_i$, while expert mixing weights depend **only** on $s_{t,i}$:

$$\mathcal{T}_t = \operatorname{TopK}\!\left(\{s'_{t,i}\}_{i=1}^E,\, K\right), \qquad g_{t,i} = \begin{cases} \dfrac{s_{t,i}}{\sum_{j \in \mathcal{T}_t} s_{t,j} + \varepsilon}, & i \in \mathcal{T}_t \\ 0, & i \notin \mathcal{T}_t \end{cases}$$

### 2. Out-of-Graph Dynamic Bias Controllers

Let $c_i = \sum_{t=1}^T \mathbb{I}[i \in \mathcal{T}_t]$ be realized token assignments per expert, $\bar{c} = \frac{K T}{E}$ the ideal balanced load, $e_i = \bar{c} - c_i$, and relative error $\tilde{e}_i = e_i / \max(\bar{c}, 1)$ masked by deadband $| \tilde{e}_i | > \tau$:

- **Sign Rule (DeepSeek-V3)**:
  $$b_i \leftarrow b_i + \gamma \operatorname{sign}(e_i)$$
- **Leaky PI Rule** (integral decay $\rho \in [0, 1]$):
  $$I_i \leftarrow \rho I_i + \tilde{e}_i, \qquad b_i \leftarrow b_i + K_p \tilde{e}_i + K_i I_i$$
- **Zero-Centering Invariance**:
  $$\mathbf{b} \leftarrow \operatorname{clip}\!\left(\mathbf{b} - \frac{1}{E}\sum_{j=1}^E b_j,\; -b_{\max},\; b_{\max}\right)$$
  Because $\operatorname{TopK}(\mathbf{s}_t + \mathbf{b})$ is shift-invariant to constant offsets on $\mathbf{b}$, zero-centering preserves identical routing decisions while eliminating global offset drift.

### 3. Auxiliary Load-Balance & Router Z-Loss Baselines

For comparison against penalty-based balancing:

$$\mathcal{L}_{\text{aux}} = \alpha E \sum_{i=1}^E f_i P_i, \qquad f_i = \frac{1}{KT}\sum_{t=1}^T \sum_{k=1}^K \mathbb{I}[\text{topk}_{t,k} = i], \qquad P_i = \frac{1}{T}\sum_{t=1}^T p_{t,i}$$

where $\sum_i f_i = \sum_i P_i = 1$, guaranteeing $\mathcal{L}_{\text{aux}} = \alpha$ at exact uniform routing, alongside ST-MoE logit stabilization:

$$\mathcal{L}_z = \frac{\lambda_z}{T}\sum_{t=1}^T \left(\log \sum_{i=1}^E \exp(z_{t,i})\right)^2$$

### 4. Capacity Planning & Load Telemetry

With capacity factor $C_f > 0$, each expert buffer holds $C = \max\!\left(1, \lceil C_f \cdot \frac{KT}{E} \rceil\right)$ tokens. Balance quality is tracked via:

$$\text{MaxVio} = \frac{\max_i c_i - \bar{c}}{\bar{c}}, \qquad \text{CV} = \frac{\sigma(c)}{\mu(c)}, \qquad J = \frac{(\sum_{i=1}^E c_i)^2}{E \sum_{i=1}^E c_i^2}$$

---

## Repository Layout

```text
moe-auxfree-router-lab/
├── data/
│   └── domain_routing_workload.json   # 64-step non-stationary 8-domain skew trace
├── src/
│   ├── __init__.py                    # Public package exports
│   ├── metrics.py                     # MaxVio, Load CV, Jain's Fairness, Gini, Entropy
│   ├── router.py                      # TopKRouter, Switch Aux Loss, Z-Loss, Capacity Plan
│   ├── moe_layer.py                   # SwiGLUExpert, Shared Experts, SparseMoELayer, TransformerBlock
│   ├── benchmark.py                   # 64-step PyTorch AdamW training & strategy benchmark
│   └── api.py                         # FastAPI service (/health, /route, /simulate, /benchmark/workload)
├── tests/
│   └── test_router_and_moe.py         # 17 unit & integration tests (invariants, convergence, API)
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

---

## Dataset Schema (`data/domain_routing_workload.json`)

The deterministic benchmark fixture contains **64 micro-batch steps** across **8 semantic domains** (`python_code`, `formal_math`, `english_prose`, `multilingual_cjk`, `json_tool_calls`, `sql_analytics`, `scientific_latex`, `conversational_qa`) spanning 5 distribution regimes:

| Steps | Regime | Dominant Shift | Dirichlet $\alpha_D$ |
| :--- | :--- | :--- | :--- |
| `0–7` | `stationary_balanced` | Near-uniform baseline mixture | `1.70 – 2.40` |
| `8–19` | `code_math_skew` | Heavy Python + Formal Math bias | `0.34 – 0.65` |
| `20–31` | `tool_burst_shift` | Sudden JSON Tool / SQL Analytics spike | `0.22 – 0.35` |
| `32–47` | `adversarial_collapse` | Single-domain bursts (up to 68% share) | `0.09 – 0.12` |
| `48–63` | `mixed_long_tail` | Gradual relaxation back to multi-domain | `0.85 – 1.90` |

Each record includes: `step_id`, `regime`, `dominant_domain`, `batch_tokens`, `seq_len`, `dirichlet_alpha`, `skew_ratio`, and normalized `domain_weights` ($\sum w_d = 1.0$).

---

## Verified Benchmark Summary

Executed locally with `python -B -m src.benchmark` across all 64 steps (`E=8`, `K=2`, `D=64`, `C_f=1.25`, `batch_tokens=256`, `AdamW`):

| Strategy | Mean MaxVio $\downarrow$ | Final MaxVio $\downarrow$ | Adversarial-Regime MaxVio $\downarrow$ | Mean Load CV $\downarrow$ | Jain's Fairness $\uparrow$ | Token Drop Rate $\downarrow$ | Final Task Loss $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `unbalanced_sigmoid_top2` | `0.8367` | `0.7969` | `1.1182` | `0.4977` | `0.7996` | `11.82%` | `0.0366` |
| `aux_loss_softmax_alpha0.01` | `0.3518` | `0.1094` | `0.4219` | `0.2231` | `0.9466` | `2.01%` | `0.0385` |
| `aux_free_sigmoid_sign_gamma0.01` | `0.3462` | `0.3438` | `0.4238` | `0.2091` | `0.9539` | `1.72%` | `0.0381` |
| `aux_free_sigmoid_pi` | **`0.3054`** | `0.1563` | **`0.3369`** | **`0.1898`** | **`0.9607`** | **`1.39%`** | `0.0381` |

Key takeaways:
- **8.5x Lower Token Drop Rate**: `aux_free_sigmoid_pi` cuts token drops from `11.82%` to `1.39%` under `C_f = 1.25` without any auxiliary loss gradient interference.
- **Superior Adversarial Resilience**: During the `adversarial_collapse` regime (up to 68% single-domain bursts), `aux_free_sigmoid_pi` bounds mean `MaxVio` to `0.3369` vs `1.1182` unbalanced and `0.4219` for Switch auxiliary loss.

---

## Quickstart

### Local Execution & Tests

```bash
pip install -r requirements.txt

# Run all 17 unit & integration tests
python -B -m unittest discover -s tests -v

# Run full 64-step comparative benchmark
python -B -m src.benchmark
```

### FastAPI Service

```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000
```

Endpoints:
- `GET /health` — runtime metadata and workload status
- `POST /route` — single-batch Top-K routing, bias update, capacity planning, and load telemetry
- `POST /simulate` — multi-step skewed load convergence simulation
- `GET /benchmark/workload` — live benchmark across the domain-skew workload trace

### Docker Compose

```bash
docker compose up --build
```
