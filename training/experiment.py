"""
training/experiment.py
-----------------------
Runs a full training run for one lambda value and returns results.
"""

import time

import torch
import torch.optim as optim

from models.network import SelfPruningNet
from training.trainer import train_one_epoch, evaluate


def run_experiment(lambda_sparse: float,
                   train_loader,
                   test_loader,
                   device,
                   epochs:     int   = 30,
                   lr:         float = 1e-3) -> dict:
    """
    Train a fresh SelfPruningNet with the given sparsity weight λ.

    Returns a dict containing:
        lambda, test_acc, sparsity, gate_vals, history, model
    """
    print(f"\n{'='*60}")
    print(f"  λ = {lambda_sparse}    (epochs={epochs})")
    print(f"{'='*60}")

    model     = SelfPruningNet(hidden_sizes=(1024, 512, 256)).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = []

    for epoch in range(1, epochs + 1):
        t0    = time.time()
        stats = train_one_epoch(model, train_loader, optimizer,
                                lambda_sparse, device)
        scheduler.step()

        sparsity = model.compute_sparsity()
        test_acc = evaluate(model, test_loader, device)
        elapsed  = time.time() - t0

        history.append({**stats, "sparsity": sparsity, "test_acc": test_acc})

        if epoch % 5 == 0 or epoch == 1:
            print(
                f"  Epoch {epoch:3d}/{epochs} | "
                f"Loss={stats['total_loss']:.4f} | "
                f"CE={stats['cls_loss']:.4f} | "
                f"TrainAcc={stats['train_acc']*100:.1f}% | "
                f"TestAcc={test_acc*100:.1f}% | "
                f"Sparsity={sparsity*100:.1f}% | "
                f"({elapsed:.1f}s)"
            )

    final_test_acc = evaluate(model, test_loader, device)
    final_sparsity = model.compute_sparsity()
    gate_vals      = model.all_gate_values()

    print(f"\n  ✓ Done  →  TestAcc={final_test_acc*100:.2f}%  "
          f"Sparsity={final_sparsity*100:.2f}%")

    return {
        "lambda"   : lambda_sparse,
        "test_acc" : final_test_acc,
        "sparsity" : final_sparsity,
        "gate_vals": gate_vals,
        "history"  : history,
        "model"    : model,
    }
