# Self-Pruning Neural Network — Tredence Case Study

A feed-forward network that **learns to prune itself during training** using
learnable sigmoid gates and an L1 sparsity regulariser.

---

## Project Structure

```
self_pruning_net/
├── main.py                    ← entry point, run this
├── requirements.txt
│
├── models/
│   ├── __init__.py
│   ├── prunable_linear.py     ← Part 1: custom PrunableLinear layer
│   └── network.py             ← SelfPruningNet + sparsity helpers
│
├── training/
│   ├── __init__.py
│   ├── trainer.py             ← train_one_epoch + evaluate
│   └── experiment.py          ← full run for one lambda value
│
├── utils/
│   ├── __init__.py
│   ├── data_loader.py         ← CIFAR-10 DataLoaders
│   └── plotting.py            ← gate histogram + training curves
│
└── outputs/                   ← auto-created on first run
    ├── gate_distribution.png
    ├── training_curves.png
    └── results_summary.json
```

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the experiment (downloads CIFAR-10 automatically)
python main.py
```

> **Tip:** With a GPU this finishes in ~15 min. On CPU allow ~1–2 hours,
> or reduce `epochs` in `main.py` for a quick test run.

---

## How It Works

### PrunableLinear (Part 1)

Each weight `w_ij` is paired with a learnable **gate score** `s_ij`.

```
gates         = sigmoid(gate_scores)       ← always in (0, 1)
pruned_weight = weight  ×  gates           ← element-wise mask
output        = input @ pruned_weight.T + bias
```

Gradients flow through both `weight` and `gate_scores` automatically
via PyTorch autograd.

### Sparsity Loss (Part 2)

```
Total Loss = CrossEntropyLoss + λ × Σ gates
```

The **L1 norm** of the gates is used because its gradient `sign(g)` is
constant — it applies the same pull toward zero regardless of magnitude.
This drives gates to *exactly* 0 (true sparsity), unlike L2 which only
asymptotically shrinks values.

### Lambda Comparison (Part 3)

Three values of λ are tested:

| λ     | Expected Effect                          |
|-------|------------------------------------------|
| 1e-5  | Mild pruning, highest accuracy           |
| 1e-4  | Balanced sparsity / accuracy trade-off   |
| 1e-3  | Aggressive pruning, lower accuracy       |

---

## Outputs

| File | Description |
|------|-------------|
| `outputs/gate_distribution.png` | Histogram of gate values for the best model (spike at 0 = pruned) |
| `outputs/training_curves.png`   | Test accuracy & sparsity over epochs for all λ |
| `outputs/results_summary.json`  | Numeric table: lambda, test_acc, sparsity |
