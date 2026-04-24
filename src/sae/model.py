from __future__ import annotations

import torch
import torch.nn as nn


class TopKSAE(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, k: int) -> None:
        super().__init__()
        self.encoder = nn.Linear(input_dim, hidden_dim, bias=True)
        self.decoder = nn.Linear(hidden_dim, input_dim, bias=True)
        self.k = k

        nn.init.orthogonal_(self.decoder.weight)
        nn.init.zeros_(self.encoder.bias)
        nn.init.zeros_(self.decoder.bias)
        self._normalize_decoder()

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        pre_activations = self.encoder(x)
        activations = torch.relu(pre_activations)
        topk_vals, topk_idx = torch.topk(activations, self.k, dim=-1)
        sparse_activations = torch.zeros_like(activations)
        sparse_activations.scatter_(-1, topk_idx, topk_vals)
        return sparse_activations

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        x_hat = self.decode(z)
        return x_hat, z

    def normalize_decoder(self) -> None:
        self._normalize_decoder()

    def _normalize_decoder(self) -> None:
        with torch.no_grad():
            norms = self.decoder.weight.norm(dim=0, keepdim=True).clamp(min=1e-8)
            self.decoder.weight.div_(norms)
