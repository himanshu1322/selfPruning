"""
training/trainer.py
--------------------
One-epoch train step + evaluation function.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def train_one_epoch(model, loader, optimizer, lambda_sparse: float, device):
    """
    Run a single training epoch.

    Total loss = CrossEntropyLoss + λ × SparsityLoss(L1 of all gates)

    Returns a dict with per-epoch metrics.
    """
    model.train()
    cls_loss_sum = sparse_loss_sum = total_loss_sum = 0.0
    correct = total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()

        logits      = model(images)
        cls_loss    = F.cross_entropy(logits, labels)
        sparse_loss = model.sparsity_loss()
        loss        = cls_loss + lambda_sparse * sparse_loss

        loss.backward()
        # Gradient clipping — prevents instability at large λ
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        cls_loss_sum    += cls_loss.item()
        sparse_loss_sum += sparse_loss.item()
        total_loss_sum  += loss.item()

        preds    = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total   += labels.size(0)

    n = len(loader)
    return {
        "cls_loss"    : cls_loss_sum    / n,
        "sparse_loss" : sparse_loss_sum / n,
        "total_loss"  : total_loss_sum  / n,
        "train_acc"   : correct / total,
    }


@torch.no_grad()
def evaluate(model, loader, device) -> float:
    """Return top-1 test accuracy."""
    model.eval()
    correct = total = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        preds   = model(images).argmax(dim=1)
        correct += (preds == labels).sum().item()
        total   += labels.size(0)
    return correct / total
