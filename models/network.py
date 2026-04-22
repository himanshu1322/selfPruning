"""
models/network.py
------------------
Feed-forward classifier for CIFAR-10 built entirely from PrunableLinear layers.
"""

import numpy as np
import torch
import torch.nn as nn

from models.prunable_linear import PrunableLinear


class SelfPruningNet(nn.Module):
    """
    MLP classifier: flattened CIFAR-10 image → 10 class logits.
    Every linear layer is a PrunableLinear so all weights have learnable gates.

    Architecture:
        Input  : 3×32×32 = 3072
        Hidden : 1024 → 512 → 256  (each followed by BN + ReLU + Dropout)
        Output : 10
    """

    def __init__(self, hidden_sizes: tuple = (1024, 512, 256)):
        super().__init__()
        input_dim = 3 * 32 * 32

        layers = []
        prev = input_dim
        for h in hidden_sizes:
            layers.append(PrunableLinear(prev, h))
            layers.append(nn.BatchNorm1d(h))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Dropout(0.3))
            prev = h

        layers.append(PrunableLinear(prev, 10))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)   # flatten
        return self.net(x)

    # ── gate helpers ──────────────────────────────────────────────────────────

    def prunable_layers(self):
        """Yield every PrunableLinear sub-module."""
        for m in self.modules():
            if isinstance(m, PrunableLinear):
                yield m

    def sparsity_loss(self) -> torch.Tensor:
        """
        L1 norm of all gate values (sum of all sigmoid outputs).

        Why L1?  Its gradient is sign(g) — a *constant* push toward zero —
        unlike L2 whose gradient vanishes as g → 0. This drives gates to
        exactly 0, producing true weight pruning.
        """
        all_gates = [torch.sigmoid(layer.gate_scores)
                     for layer in self.prunable_layers()]
        return torch.cat([g.reshape(-1) for g in all_gates]).sum()

    def compute_sparsity(self, threshold: float = 1e-2) -> float:
        """Fraction of weights with gate value below *threshold*."""
        total = pruned = 0
        with torch.no_grad():
            for layer in self.prunable_layers():
                g      = layer.get_gates()
                total  += g.numel()
                pruned += (g < threshold).sum().item()
        return pruned / total if total > 0 else 0.0

    def all_gate_values(self) -> np.ndarray:
        """Collect all gate values into a single flat numpy array."""
        vals = []
        with torch.no_grad():
            for layer in self.prunable_layers():
                vals.append(layer.get_gates().cpu().numpy().ravel())
        return np.concatenate(vals)
