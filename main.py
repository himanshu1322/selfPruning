"""
main.py
--------
Entry point for the Self-Pruning Neural Network experiment.

Usage:
    python main.py

Outputs (written to ./outputs/):
    gate_distribution.png   — gate histogram for the best model
    training_curves.png     — accuracy & sparsity curves for all λ values
    results_summary.json    — numeric results table

The script trains three independent models (low / medium / high λ) and
prints a comparison table to the console.
"""

import json
import os

import torch

from training.experiment import run_experiment
from utils.data_loader   import get_dataloaders
from utils.plotting      import plot_gate_distribution, plot_training_curves

# ── output directory ──────────────────────────────────────────────────────────
os.makedirs("outputs", exist_ok=True)


def print_results_table(results: list):
    print("\n" + "─" * 52)
    print(f"{'Lambda':>10} | {'Test Accuracy':>14} | {'Sparsity (%)':>12}")
    print("─" * 52)
    for r in results:
        print(f"{r['lambda']:>10} | "
              f"{r['test_acc']*100:>13.2f}% | "
              f"{r['sparsity']*100:>11.2f}%")
    print("─" * 52)


def main():
    # ── device ────────────────────────────────────────────────────────────────
    device = torch.device(
        "cuda" if torch.cuda.is_available()       else
        "mps"  if torch.backends.mps.is_available() else
        "cpu"
    )
    print(f"\nUsing device: {device}")

    # ── data ──────────────────────────────────────────────────────────────────
    train_loader, test_loader = get_dataloaders(batch_size=128)

    # ── lambda grid: low / medium / high ──────────────────────────────────────
    lambdas = [1e-5, 1e-4, 1e-3]
    epochs  = 30    # increase to 60–80 on a GPU for better accuracy

    results = []
    for lam in lambdas:
        r = run_experiment(lam, train_loader, test_loader,
                           device, epochs=epochs)
        results.append(r)

    # ── console summary ───────────────────────────────────────────────────────
    print_results_table(results)

    # ── plots ─────────────────────────────────────────────────────────────────
    plot_gate_distribution(results, save_path="outputs/gate_distribution.png")
    plot_training_curves  (results, save_path="outputs/training_curves.png")

    # ── JSON summary ──────────────────────────────────────────────────────────
    summary = [
        {
            "lambda"   : r["lambda"],
            "test_acc" : round(r["test_acc"] * 100, 2),
            "sparsity" : round(r["sparsity"] * 100, 2),
        }
        for r in results
    ]
    with open("outputs/results_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n  All outputs saved to ./outputs/")
    print("Done ✓\n")


if __name__ == "__main__":
    main()
