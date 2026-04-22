"""
utils/plotting.py
------------------
All matplotlib visualisations for the self-pruning experiment.
"""

import matplotlib
matplotlib.use("Agg")          # non-interactive — safe on any machine
import matplotlib.pyplot as plt


def plot_gate_distribution(results: list, save_path: str = "outputs/gate_distribution.png"):
    """
    Histogram of gate values for the best-accuracy model.

    A successful run shows:
      • Large spike at gate ≈ 0  (pruned / dead connections)
      • Diffuse cluster near 0.5–1.0  (active connections)
    """
    best = max(results, key=lambda r: r["test_acc"])

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(best["gate_vals"], bins=100,
            color="#2563EB", edgecolor="white", linewidth=0.4, alpha=0.85)
    ax.axvline(x=0.01, color="#DC2626", linestyle="--", linewidth=1.4,
               label="Pruning threshold (0.01)")
    ax.set_xlabel("Gate value  σ(s)", fontsize=13)
    ax.set_ylabel("Count",            fontsize=13)
    ax.set_title(
        f"Gate-value distribution  |  λ={best['lambda']}  |  "
        f"TestAcc={best['test_acc']*100:.2f}%  |  "
        f"Sparsity={best['sparsity']*100:.2f}%",
        fontsize=11
    )
    ax.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  [Saved] {save_path}")


def plot_training_curves(results: list, save_path: str = "outputs/training_curves.png"):
    """
    Side-by-side line plots of Test Accuracy and Sparsity over epochs
    for every lambda value tested.
    """
    colours = ["#2563EB", "#DC2626", "#16A34A"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for r, colour in zip(results, colours):
        epochs   = range(1, len(r["history"]) + 1)
        acc_vals = [h["test_acc"] * 100  for h in r["history"]]
        spr_vals = [h["sparsity"] * 100  for h in r["history"]]
        label    = f"λ = {r['lambda']}"

        axes[0].plot(epochs, acc_vals, color=colour, linewidth=2, label=label)
        axes[1].plot(epochs, spr_vals, color=colour, linewidth=2, label=label)

    for ax, title, ylabel in zip(
        axes,
        ["Test Accuracy vs Epoch", "Sparsity Level vs Epoch"],
        ["Test Accuracy (%)",      "Sparsity (%)"]
    ):
        ax.set_title(title,   fontsize=13)
        ax.set_xlabel("Epoch", fontsize=11)
        ax.set_ylabel(ylabel,  fontsize=11)
        ax.legend(fontsize=10)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  [Saved] {save_path}")
