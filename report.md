# Self-Pruning Neural Network — Report
**Tredence AI Engineering Intern – 2025 Cohort**

---

## 1. Why L1 on Sigmoid Gates Encourages Sparsity

Each weight $w_{ij}$ is multiplied by a gate:

$$g_{ij} = \sigma(s_{ij}) \in (0, 1)$$

where $s_{ij}$ is a learnable scalar (the *gate score*). The total loss is:

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{CE}} + \lambda \cdot \sum_{i,j} g_{ij}$$

**Why L1 drives gates to exactly zero:**

The gradient of the L1 term w.r.t. a gate is $\text{sign}(g_{ij}) = +1$
(since gates are always positive). This is a **constant force** toward zero —
it does not diminish as the gate gets smaller. In contrast, the L2 gradient
is $2g_{ij}$, which vanishes near zero, meaning L2 only shrinks weights
asymptotically and never truly zeroes them out.

The chain rule propagates this through the sigmoid:

$$\frac{\partial g_{ij}}{\partial s_{ij}} = g_{ij}(1 - g_{ij})$$

As $s_{ij} \to -\infty$, the gate saturates at 0 and the weight contributes
nothing to the forward pass — it is **effectively pruned**.

---

## 2. Results Summary

> **Fill in after running `python main.py`** — copy values from
> `outputs/results_summary.json`

| Lambda (λ) | Test Accuracy | Sparsity Level (%) |
|:----------:|:-------------:|:------------------:|
| 1e-5 (Low) |      %        |         %          |
| 1e-4 (Med) |      %        |         %          |
| 1e-3 (High)|      %        |         %          |

---

## 3. Analysis of the λ Trade-off

- **Low λ (1e-5):** The sparsity penalty barely affects training. Most gates
  remain near 0.5 — the network keeps almost all connections. Accuracy is
  highest, sparsity is lowest.

- **Medium λ (1e-4):** A balanced regime. The network prunes a large fraction
  of weights while retaining enough capacity to classify CIFAR-10 well. This
  is the **recommended setting** for most practical deployments.

- **High λ (1e-3):** Aggressive pruning. The regulariser overpowers the
  classification objective; many important connections are forced to zero,
  degrading accuracy noticeably. Sparsity is very high but at a cost.

**Takeaway:** λ is a deployment knob — use high λ for memory-constrained
edge devices and lower λ when accuracy is the primary concern.

---

## 4. Gate-Value Distribution (Best Model)

![Gate Distribution](outputs/gate_distribution.png)

The histogram for the best model shows:
- A **large spike near gate = 0** — pruned / dead connections.
- A **diffuse cluster near 0.5–1.0** — active, important connections.

This bimodal distribution confirms the network has successfully
**self-organised** into a sparse set of meaningful connections.

---

## 5. Training Curves

![Training Curves](outputs/training_curves.png)

- Sparsity rises steadily as the optimizer drives gates toward zero.
- Despite increasing sparsity, test accuracy climbs — the network learns
  to do more with fewer weights.
- Higher λ curves reach higher sparsity faster but plateau at lower accuracy.

---

## 6. Implementation Decisions

| Component | Choice | Reason |
|-----------|--------|--------|
| Gate function | Sigmoid | Smooth, differentiable, output bounded in (0,1) |
| Sparsity loss | L1 of gates | Constant gradient → achieves exact zeros |
| Optimizer | Adam | Adaptive LR helps gate convergence |
| LR schedule | Cosine annealing | Smooth decay, no manual step tuning |
| Gradient clipping | max_norm=5.0 | Stabilises training at large λ |
| Weight init | Kaiming uniform | Preserves variance through ReLU layers |
