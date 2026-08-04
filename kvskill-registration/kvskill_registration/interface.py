"""The per-model interface: the only trainable parameters, shared across injection layers."""

from __future__ import annotations

import torch
import torch.nn as nn


class ModelInterface(nn.Module):
    def __init__(self, d_m: int, d_s: int, inject_layers: list[int],
                 gate_bias_init: float = -2.0, gain_init: float = 0.0, rank: int = 0):
        super().__init__()
        self.d_m, self.d_s, self.rank = d_m, d_s, rank
        self.inject_layers = list(inject_layers)
        self._pos = {li: k for k, li in enumerate(self.inject_layers)}
        if rank and rank > 0:
            self.A = nn.Sequential(nn.Linear(d_m, rank, bias=False), nn.Linear(rank, d_s, bias=False))
            self.B = nn.Sequential(nn.Linear(d_s, rank, bias=False), nn.Linear(rank, d_m, bias=False))
            nn.init.zeros_(self.B[-1].weight)
        else:
            self.A = nn.Linear(d_m, d_s, bias=False)
            self.B = nn.Linear(d_s, d_m, bias=False)
            nn.init.zeros_(self.B.weight)
        self.gate_w = nn.Parameter(torch.zeros(d_m))
        self.gate_b = nn.Parameter(torch.full((len(self.inject_layers),), float(gate_bias_init)))
        self.log_gain = nn.Parameter(torch.full((len(self.inject_layers),), float(gain_init)))

    def query(self, h_norm: torch.Tensor) -> torch.Tensor:
        q = self.A(h_norm)
        return q / (q.norm(dim=-1, keepdim=True) + 1e-6)

    def gate(self, h_norm: torch.Tensor, layer_idx: int) -> torch.Tensor:
        p = self._pos[layer_idx]
        return torch.sigmoid(h_norm @ self.gate_w + self.gate_b[p]).unsqueeze(-1)

    def gain(self, layer_idx: int) -> torch.Tensor:
        return self.log_gain[self._pos[layer_idx]].exp()

    def write(self, r: torch.Tensor) -> torch.Tensor:
        return self.B(r)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
