"""
models/prunable_linear.py
--------------------------
Custom linear layer with learnable sigmoid gates.

Each weight w_ij is multiplied by a gate g_ij = sigmoid(s_ij) ∈ (0,1).
When g_ij → 0, the weight is effectively pruned from the network.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class PrunableLinear(nn.Module):
    """
    Drop-in replacement for nn.Linear with per-weight learnable gates.

    Forward pass:
        gates         = sigmoid(gate_scores)        ∈ (0, 1)
        pruned_weight = weight ⊙ gates              element-wise
        output        = input @ pruned_weight.T + bias
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features  = in_features
        self.out_features = out_features

        # Standard weight & bias
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)

        # Gate scores — same shape as weight, initialised at 0 → gates start at 0.5
        self.gate_scores = nn.Parameter(torch.zeros(out_features, in_features))

        # Kaiming uniform init (same as nn.Linear)
        nn.init.kaiming_uniform_(self.weight, a=np.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1.0 / np.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gates          = torch.sigmoid(self.gate_scores)   # gradient flows here
        pruned_weights = self.weight * gates
        return F.linear(x, pruned_weights, self.bias)

    def get_gates(self) -> torch.Tensor:
        """Return detached gate values (for analysis only)."""
        with torch.no_grad():
            return torch.sigmoid(self.gate_scores)

    def extra_repr(self) -> str:
        return (f"in_features={self.in_features}, "
                f"out_features={self.out_features}, "
                f"bias={self.bias is not None}")
