"""Twilight encoder (method_v14 Sections 7, 8, 10), POC variant.

tokenizer -> L factorized blocks -> final LN -> per-variable output heads with
the twin anchor skip (twin variable = raw-ERA5 anchor + learned correction;
untwinned variable = direct prediction). Outputs live in normalized AWS space;
denormalization happens in the caller.
"""

from __future__ import annotations

import torch
from torch import nn

from .block import TwilightBlock
from .tokenizer import TwilightTokenizer


class TwilightModel(nn.Module):
    def __init__(
        self,
        D: int,
        D_e: int,
        h: int,
        L: int,
        H: int,
        ffn_dim: int,
        dropout: float,
        is_twin: torch.Tensor,
        pi_e2a: torch.Tensor,
        pi_a2e: torch.Tensor,
        temporal_diag_mask: bool = True,
        n_positions: int = 0,
        R: torch.Tensor | None = None,
        dgab: str = "on",
        b_twin: float = 2.0,
        b_rel: float = 1.0,
        gate: str = "on",
        alpha: float = 0.5,
        w_gate_init: float = 4.0,
        b_gate_init: float = -2.0,
        frozen_era5: bool = False,
    ):
        super().__init__()
        self.D = D
        self.alpha = alpha
        if R is None:  # no relationship prior supplied -> twin-only DGAB
            R = torch.eye(D, dtype=torch.bool)
        self.tokenizer = TwilightTokenizer(D, h, pi_e2a, dropout, n_positions)
        self.blocks = nn.ModuleList(
            [
                TwilightBlock(
                    h,
                    H,
                    ffn_dim,
                    dropout,
                    temporal_diag_mask,
                    D=D,
                    D_e=D_e,
                    R=R,
                    is_twin=is_twin,
                    pi_e2a=pi_e2a,
                    pi_a2e=pi_a2e,
                    b_twin=b_twin,
                    b_rel=b_rel,
                    dgab=dgab,
                    gate=gate,
                    w_gate_init=w_gate_init,
                    b_gate_init=b_gate_init,
                    frozen_era5=frozen_era5,
                )
                for _ in range(L)
            ]
        )
        self.ln_final = nn.LayerNorm(h)
        self.output_heads = nn.ModuleList([nn.Linear(h, 1) for _ in range(D)])
        self.register_buffer("is_twin", is_twin)
        self.register_buffer("pi_a2e", pi_a2e)
        # Gate quality map indexed by provenance code (method_v14 §9.1):
        # observed -> 1, twin-filled -> alpha, zero-filled -> 0. A buffer so it
        # follows the model's device instead of being rebuilt every forward.
        self.register_buffer("qmap", torch.tensor([1.0, alpha, 0.0]))

    def forward(
        self,
        X_tilde: torch.Tensor,  # (B, T, D)
        P_eff: torch.Tensor,  # (B, T, D) long
        E_norm: torch.Tensor,  # (B, T, D_e)
        time_feat: torch.Tensor,  # (B, T, 5)
    ) -> torch.Tensor:
        Z, Y = self.tokenizer(X_tilde, P_eff, E_norm, time_feat)
        qmap = getattr(self, "qmap", None)
        if qmap is None:  # pre-buffer checkpoints
            qmap = torch.tensor(
                [1.0, getattr(self, "alpha", 0.5), 0.0],
                device=P_eff.device,
                dtype=Z.dtype,
            )
        Q_quality = qmap[P_eff]  # (B, T, D)
        for block in self.blocks:
            Z, Y = block(Z, Y, Q_quality)
        Z = self.ln_final(Z)  # (B, T, D, h)

        # Per-variable heads applied as one batched matmul; parameters stay in
        # the ModuleList, so existing checkpoints load unchanged.
        W = torch.cat([head.weight for head in self.output_heads])  # (D, h)
        b = torch.cat([head.bias for head in self.output_heads])  # (D,)
        correction = torch.einsum("btdh,dh->btd", Z, W) + b  # (B, T, D)

        # Anchor skip (Section 10): twin variables output anchor + correction.
        anchor = E_norm[:, :, self.pi_a2e.clamp(min=0)]  # (B, T, D)
        return torch.where(self.is_twin, anchor + correction, correction)
