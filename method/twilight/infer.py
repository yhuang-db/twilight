"""Sliding-window inference (method_v14 Section 13), POC variant.

One forward pass per window; overlapping windows are averaged with triangular
weights (a window's prediction counts most at its centre, where attention has
two-sided context, and least at its edges), then only the originally-missing
cells are filled. No projection step.
"""

from __future__ import annotations

import numpy as np
import torch

from .data import Bundle, make_X_tilde, provenance, window_starts
from .model import TwilightModel


@torch.no_grad()
def impute_full(
    model: TwilightModel, bundle: Bundle, hp: dict, device: torch.device
) -> np.ndarray:
    """Return the imputed AWS series in physical units, shape (T, D); observed
    cells keep their original values, missing cells take the model prediction."""
    model.eval()
    T = int(hp["window_len"])
    stride = int(hp["stride_infer"])
    batch = int(hp.get("batch_size", 8))
    Ttot, D = bundle.T, bundle.D
    pos = (np.arange(T) / T).astype(np.float32)

    pred_sum = np.zeros((Ttot, D), dtype=np.float64)
    pred_cnt = np.zeros((Ttot, D), dtype=np.float64)
    # Triangular overlap weights; they cancel wherever a single window is the
    # only coverage (e.g. the record boundaries).
    w_tri = np.minimum(np.arange(1, T + 1), np.arange(T, 0, -1)).astype(np.float64)

    starts = window_starts(Ttot, T, stride)
    for k in range(0, len(starts), batch):
        chunk = starts[k : k + batch]
        Xt, Pe, En, Tf = [], [], [], []
        for s in chunk:
            sl = slice(s, s + T)
            M = bundle.M[sl]
            tf = bundle.time_feat[sl].copy()
            tf[:, 4] = pos[: len(tf)]
            Xt.append(
                make_X_tilde(
                    bundle.X_norm[sl],
                    bundle.E_norm[sl],
                    M,
                    bundle.is_twin,
                    bundle.pi_a2e,
                )
            )
            Pe.append(provenance(M, bundle.is_twin))
            En.append(bundle.E_norm[sl])
            Tf.append(tf)

        def b(a, dt=torch.float32):
            return torch.as_tensor(np.stack(a), dtype=dt, device=device)

        X_hat = model(b(Xt), b(Pe, torch.long), b(En), b(Tf)).cpu().numpy()  # (B, T, D)
        for j, s in enumerate(chunk):
            sl = slice(s, s + T)
            X_hat_phys = X_hat[j] * bundle.sigma_x + bundle.mu_x
            L = min(T, Ttot - s)
            w = w_tri[:L, None]
            pred_sum[sl] += X_hat_phys[:L] * w
            pred_cnt[sl] += w

    avg = pred_sum / np.maximum(pred_cnt, 1.0)
    return np.where(bundle.M, bundle.X_phys, avg)  # observed cells kept exactly
