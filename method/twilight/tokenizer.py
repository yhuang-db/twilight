"""Token construction (method_v14 Section 5).

AWS token = value + variable + time + source + provenance (5 embeddings).
ERA5 token = value + variable + time + source (4 embeddings; ERA5 is complete,
so it carries no provenance). The value/variable/time projections are shared
across the two streams; ERA5 borrows its twin's variable embedding row.
"""

from __future__ import annotations

import math

import torch
from torch import nn


def _sinusoidal_pe(n_positions: int, d: int) -> torch.Tensor:
    """Standard Transformer (Vaswani et al. 2017) fixed sinusoidal positional
    encoding over an absolute position index: ``pe[pos, 2i] = sin(pos /
    10000^(2i/d))``, ``pe[pos, 2i+1] = cos(pos / 10000^(2i/d))``. The
    multi-frequency basis makes query-key dot products a function of the offset
    (i - j) that peaks at i = j, so attention can express a sharp local
    preference (assumes ``d`` even)."""
    pe = torch.zeros(n_positions, d)
    position = torch.arange(n_positions, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, d, 2, dtype=torch.float32) * -(math.log(10000.0) / d)
    )
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe


class TwilightTokenizer(nn.Module):
    def __init__(
        self,
        D: int,
        h: int,
        pi_e2a: torch.Tensor,
        dropout: float,
        n_positions: int = 0,
    ):
        super().__init__()
        self.D = D
        self.h = h
        self.val_proj = nn.Linear(1, h)
        self.var_emb = nn.Embedding(D, h)
        self.src_emb = nn.Embedding(2, h)  # 0 = AWS, 1 = ERA5
        self.prov_emb = nn.Embedding(3, h)  # 0 obs / 1 twin-filled / 2 zero-filled
        self.time_proj = nn.Linear(5, h)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer("pi_e2a", pi_e2a)
        self.register_buffer("aws_var_ids", torch.arange(D))

        nn.init.normal_(self.var_emb.weight, std=0.02)
        nn.init.normal_(self.src_emb.weight, std=0.02)
        nn.init.normal_(self.prov_emb.weight, std=0.02)

        # Sinusoidal PE over the within-window position; added to the AWS stream
        # (the only stream with temporal self-attention). Shape (1, T, 1, h) so
        # it broadcasts across batch and variables. Own additive path, not the
        # shared time_proj that carries the cyclic calendar features. Always on.
        pe = _sinusoidal_pe(n_positions, h).view(1, n_positions, 1, h)
        self.register_buffer("pos_pe", pe)

    def forward(
        self,
        X_tilde: torch.Tensor,  # (B, T, D)
        P_eff: torch.Tensor,  # (B, T, D) long
        E_norm: torch.Tensor,  # (B, T, D_e)
        time_feat: torch.Tensor,  # (B, T, 5)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        e_time = self.time_proj(time_feat)  # (B, T, h)

        # AWS stream -> (B, T, D, h)
        z = self.val_proj(X_tilde.unsqueeze(-1))
        z = z + self.var_emb(self.aws_var_ids)  # (D, h) broadcast
        z = z + e_time.unsqueeze(2)
        z = z + self.src_emb.weight[0]
        z = z + self.prov_emb(P_eff)
        z = z + self.pos_pe[:, : z.shape[1]]
        Z0 = self.dropout(z)

        # ERA5 stream -> (B, T, D_e, h)
        y = self.val_proj(E_norm.unsqueeze(-1))
        y = y + self.var_emb(self.pi_e2a)  # twin pairs share variable embedding
        y = y + e_time.unsqueeze(2)
        y = y + self.src_emb.weight[1]
        Y0 = self.dropout(y)

        return Z0, Y0
