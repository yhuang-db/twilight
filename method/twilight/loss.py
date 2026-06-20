"""SAITS joint loss (method_v14 Section 11). No physics term in the POC.

L = L_imp(Omega_art) + lambda_obs * L_rec(Omega_obs), both in normalized space.
  Omega_art = observed in reality but artificially hidden  (imputation target)
  Omega_obs = observed AND visible to the model            (reconstruction target)

Two flag-controlled variants (both off by default, preserving the spec form):
  per_variable : average each variable's masked mean first, then across
                 variables, so a high-residual variable (e.g. a weakly twinned
                 rh) cannot dominate the gradient of the others.
  huber_delta  : > 0 swaps the squared error for a Huber loss with that delta
                 (normalized units), softening the pull of sensor spikes.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _elementwise(
    pred: torch.Tensor, target: torch.Tensor, huber_delta: float
) -> torch.Tensor:
    if huber_delta > 0:
        return F.huber_loss(pred, target, reduction="none", delta=huber_delta)
    return (pred - target) ** 2


def _masked_mean(
    err: torch.Tensor, mask: torch.Tensor, per_variable: bool
) -> torch.Tensor:
    m = mask.float()
    if not per_variable:
        n = m.sum()
        if n == 0:
            return err.new_zeros(())
        return (err * m).sum() / n
    n_d = m.sum(dim=(0, 1))  # (D,)
    valid = n_d > 0
    if not valid.any():
        return err.new_zeros(())
    mean_d = (err * m).sum(dim=(0, 1))[valid] / n_d[valid]
    return mean_d.mean()


def joint_loss(
    X_hat: torch.Tensor,  # (B, T, D) normalized predictions
    X_norm: torch.Tensor,  # (B, T, D) normalized targets (finite at observed cells)
    omega_art: torch.Tensor,  # (B, T, D) bool
    omega_obs: torch.Tensor,  # (B, T, D) bool
    lambda_obs: float,
    *,
    per_variable: bool = False,
    huber_delta: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    err = _elementwise(X_hat, X_norm, huber_delta)
    l_imp = _masked_mean(err, omega_art, per_variable)
    l_rec = _masked_mean(err, omega_obs, per_variable)
    return l_imp + lambda_obs * l_rec, l_imp, l_rec
