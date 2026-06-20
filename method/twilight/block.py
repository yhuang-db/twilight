"""Factorized attention block (method_v14 Section 8), POC variant.

Four attentions in a fixed sequence:
  1. temporal self-attention on AWS (over time, per variable)
  2. cross-variable self-attention on AWS (over variables, per timestep)
  3. backward calibration: ERA5 queries AWS (per timestep)
  4. forward prediction: AWS queries calibrated ERA5 (per timestep)
plus a per-stream FFN. Pre-LayerNorm residual form throughout.

Domain-Guided Attention Bias (DGAB, Section 6) warm-starts the three *cross*
attentions (cross-variable, backward, forward); the temporal attention has none
(its signal is intra-variable). The backward calibration is gated by a per-block
reliability gate (method_v14 §8.4/§9; flag-controlled on/off/fixed).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


def _split_heads(x: torch.Tensor, H: int) -> torch.Tensor:
    """(..., S, h) -> (..., H, S, h_head)."""
    *lead, S, h = x.shape
    x = x.view(*lead, S, H, h // H)
    return x.transpose(-3, -2)


def _merge_heads(x: torch.Tensor) -> torch.Tensor:
    """(..., H, S, h_head) -> (..., S, h)."""
    x = x.transpose(-3, -2).contiguous()
    *lead, S, H, hd = x.shape
    return x.view(*lead, S, H * hd)


def _attention(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    diag_mask: bool = False,
    bias: torch.Tensor | None = None,
    return_attn: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Scaled dot-product attention over the last token axis. ``bias`` (if given)
    is added to the logits before softmax — the Domain-Guided Attention Bias
    (Section 6), broadcastable to the score shape. With ``diag_mask`` the self
    position is forbidden (SAITS diagonal mask): a query cannot attend to its own
    token, so reconstruction must come from other positions instead of copying
    the (possibly filled) input. Q (..., H, Sq, hd); K, V (..., H, Sk, hd) ->
    (..., H, Sq, hd)."""
    scores = (Q @ K.transpose(-1, -2)) / math.sqrt(Q.shape[-1])
    if bias is not None:
        scores = scores + bias
    if diag_mask:
        eye = torch.eye(scores.shape[-1], dtype=torch.bool, device=scores.device)
        scores = scores.masked_fill(eye, float("-inf"))
    attn = F.softmax(scores, dim=-1)
    out = attn @ V
    return (out, attn) if return_attn else out


def _init_dgab(
    D: int,
    D_e: int,
    R,
    is_twin,
    pi_e2a,
    pi_a2e,
    b_twin: float,
    b_rel: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Warm-start the three DGAB matrices from the twin map + relationship matrix
    R (Section 6.1-6.3). b_twin > b_rel > 0; B_cv diagonal stays 0."""
    B_cv = torch.zeros(D, D)
    for d1 in range(D):
        for d2 in range(D):
            if d1 != d2 and bool(R[d1][d2]):
                B_cv[d1, d2] = b_rel
    B_bwd = torch.zeros(D_e, D)
    for d_e in range(D_e):
        t = int(pi_e2a[d_e])  # AWS twin of this ERA5 variable
        for d in range(D):
            if d == t:
                B_bwd[d_e, d] = b_twin
            elif bool(R[t][d]):
                B_bwd[d_e, d] = b_rel
    B_fwd = torch.zeros(D, D_e)
    for d in range(D):
        for d_e in range(D_e):
            if bool(is_twin[d]) and int(pi_a2e[d]) == d_e:
                B_fwd[d, d_e] = b_twin
            elif bool(R[d][int(pi_e2a[d_e])]):
                B_fwd[d, d_e] = b_rel
    return B_cv, B_bwd, B_fwd


class TwilightBlock(nn.Module):
    def __init__(
        self,
        h: int,
        H: int,
        ffn_dim: int,
        dropout: float,
        temporal_diag_mask: bool = False,
        *,
        D: int,
        D_e: int,
        R,
        is_twin,
        pi_e2a,
        pi_a2e,
        b_twin: float = 2.0,
        b_rel: float = 1.0,
        dgab: str = "on",
        gate: str = "on",
        w_gate_init: float = 4.0,
        b_gate_init: float = -2.0,
        frozen_era5: bool = False,
    ):
        super().__init__()
        self.H = H
        self.temporal_diag_mask = temporal_diag_mask
        # Frozen exogenous ERA5: ERA5 tokens are never updated (no backward
        # calibration, no ERA5 FFN) -- a one-directional ERA5 -> AWS baseline.
        self.frozen_era5 = frozen_era5

        self.ln_A = nn.LayerNorm(h)
        self.ln_B = nn.LayerNorm(h)
        self.ln_C = nn.LayerNorm(h)
        self.ln_D = nn.LayerNorm(h)
        self.ln_E = nn.LayerNorm(h)
        self.ln_F = nn.LayerNorm(h)
        self.ln_G = nn.LayerNorm(h)

        self.temp_qkv = nn.Linear(h, 3 * h)
        self.temp_out = nn.Linear(h, h)

        self.cv_qkv = nn.Linear(h, 3 * h)
        self.cv_out = nn.Linear(h, h)

        self.bwd_q = nn.Linear(h, h)
        self.bwd_kv = nn.Linear(h, 2 * h)
        self.bwd_out = nn.Linear(h, h)

        self.fwd_q = nn.Linear(h, h)
        self.fwd_kv = nn.Linear(h, 2 * h)
        self.fwd_out = nn.Linear(h, h)

        self.era5_ffn = nn.Sequential(
            nn.Linear(h, ffn_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(ffn_dim, h)
        )
        self.promice_ffn = nn.Sequential(
            nn.Linear(h, ffn_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(ffn_dim, h)
        )
        self.drop = nn.Dropout(dropout)

        # DGAB (Section 6): three biases on the cross attentions. "on" =
        # warm-start from the twin map + R, learnable; "off" = zero-init but
        # learnable (no structural prior); "fixed" = warm-start, frozen. Never
        # weight-decayed (see train._param_groups).
        B_cv, B_bwd, B_fwd = _init_dgab(
            D, D_e, R, is_twin, pi_e2a, pi_a2e, b_twin, b_rel
        )
        if dgab == "off":
            B_cv, B_bwd, B_fwd = (
                torch.zeros_like(B_cv),
                torch.zeros_like(B_bwd),
                torch.zeros_like(B_fwd),
            )
        learn = dgab != "fixed"
        self.dgab_cv = nn.Parameter(B_cv, requires_grad=learn)
        self.dgab_bwd = nn.Parameter(B_bwd, requires_grad=learn)
        self.dgab_fwd = nn.Parameter(B_fwd, requires_grad=learn)

        # Backward-calibration reliability gate (method_v14 §8.4/§9): per-block
        # scalars created only when active, so gate="off" reproduces the no-gate
        # POC and pre-gate checkpoints stay loadable (forward is getattr-guarded).
        # "fixed" freezes them (static-gate ablation). Not weight-decayed (ndim 0).
        if gate != "off":
            learn_gate = gate != "fixed"
            self.w_g = nn.Parameter(torch.tensor(w_gate_init), requires_grad=learn_gate)
            self.b_g = nn.Parameter(torch.tensor(b_gate_init), requires_grad=learn_gate)
            # Realized-gate-openness probe (off by default, zero overhead): when
            # capture_gate is set, accumulate sum/count of the per-cell gate g
            # plus a histogram of the gate input c (context-quality) so an
            # analysis pass can read this block's mean openness and whether c has
            # a low tail (i.e. any genuinely low-quality context to act on).
            self.capture_gate = False
            self._g_sum = 0.0
            self._g_cnt = 0
            self._c_hist = torch.zeros(10)  # c binned over [0, 1]
            self._c_min = 1.0

    def forward(
        self,
        Z_in: torch.Tensor,
        Y_in: torch.Tensor,
        Q_quality: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        H = self.H

        def bias(name):  # (X, Y) -> (1, 1, 1, X, Y); None for pre-DGAB checkpoints
            p = getattr(self, name, None)
            return None if p is None else p.view(1, 1, 1, *p.shape)

        # --- Step 1: temporal self-attention on AWS (per variable, over time) ---
        # Optional SAITS diagonal mask: a timestep cannot read its own (filled)
        # token, forcing reconstruction from temporal neighbours (sharp short-gap
        # interpolation). Only this temporal attention is masked.
        h_a = self.ln_A(Z_in).transpose(1, 2)  # (B, D, T, h)
        q, k, v = self.temp_qkv(h_a).chunk(3, dim=-1)
        ctx = _attention(
            _split_heads(q, H),
            _split_heads(k, H),
            _split_heads(v, H),
            diag_mask=self.temporal_diag_mask,
        )
        out = self.temp_out(_merge_heads(ctx)).transpose(1, 2)  # (B, T, D, h)
        Z1 = Z_in + self.drop(out)

        # --- Step 2: cross-variable self-attention on AWS (per timestep) ---
        h_b = self.ln_B(Z1)  # (B, T, D, h)
        q, k, v = self.cv_qkv(h_b).chunk(3, dim=-1)
        ctx = _attention(
            _split_heads(q, H),
            _split_heads(k, H),
            _split_heads(v, H),
            bias=bias("dgab_cv"),
        )
        Z2 = Z1 + self.drop(self.cv_out(_merge_heads(ctx)))

        # --- LN-C junction: K/V for backward, Q for forward ---
        Z2n = self.ln_C(Z2)  # (B, T, D, h)

        if getattr(self, "frozen_era5", False):
            # Frozen exogenous ERA5: skip backward calibration (Step 4) AND the
            # ERA5 FFN (Step 5), so Y_out = Y_in unchanged in every block -- the
            # tokenized anchor is reused verbatim and the AWS stream is imputed
            # one-directionally from it via the forward prediction below. No
            # AWS -> ERA5 path exists, so PROMICE cannot contaminate the ERA5.
            Y_out = Y_in
        else:
            # --- Step 4: backward calibration (ERA5 queries AWS), gated (§8.4) ---
            h_d = self.ln_D(Y_in)  # (B, T, D_e, h)
            q = self.bwd_q(h_d)
            k, v = self.bwd_kv(Z2n).chunk(2, dim=-1)
            ctx, attn = _attention(
                _split_heads(q, H),
                _split_heads(k, H),
                _split_heads(v, H),
                bias=bias("dgab_bwd"),
                return_attn=True,
            )
            delta = self.bwd_out(_merge_heads(ctx))  # (B, T, D_e, h)
            # Reliability gate: scale the calibration message by the attention-
            # weighted quality of the AWS context each ERA5 token read.
            # attn.detach() stops the gradient (the same attn still drives delta),
            # so the gate can't game attention. getattr-guarded -> gate="off" skips.
            if getattr(self, "w_g", None) is not None and Q_quality is not None:
                aw = attn.detach().mean(dim=2)  # (B, T, D_e, D) head-averaged
                c = torch.einsum("btij,btj->bti", aw, Q_quality)  # (B, T, D_e)
                g = torch.sigmoid(self.w_g * c + self.b_g).unsqueeze(-1)
                if getattr(self, "capture_gate", False):
                    self._g_sum += float(g.sum())
                    self._g_cnt += int(g.numel())
                    cf = c.detach().reshape(-1).float().cpu()
                    self._c_hist += torch.histc(cf, bins=10, min=0.0, max=1.0)
                    self._c_min = min(self._c_min, float(cf.min()))
                Y2 = Y_in + g * self.drop(delta)
            else:
                Y2 = Y_in + self.drop(delta)

            # --- Step 5: ERA5 FFN ---
            Y_out = Y2 + self.era5_ffn(self.ln_E(Y2))

        # --- Step 6: forward prediction (AWS queries calibrated ERA5) ---
        h_f = self.ln_F(Y_out)  # (B, T, D_e, h)
        q = self.fwd_q(Z2n)
        k, v = self.fwd_kv(h_f).chunk(2, dim=-1)
        ctx = _attention(
            _split_heads(q, H),
            _split_heads(k, H),
            _split_heads(v, H),
            bias=bias("dgab_fwd"),
        )
        out = self.fwd_out(_merge_heads(ctx))  # (B, T, D, h)
        Z3 = Z2 + self.drop(out)  # residual on UNNORMALIZED Z2

        # --- Step 7: AWS FFN ---
        Z_out = Z3 + self.promice_ffn(self.ln_G(Z3))

        return Z_out, Y_out
