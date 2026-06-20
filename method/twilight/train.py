"""Self-supervised training (method_v14 Section 12 + masking policy), POC variant.

Each epoch draws ONE global artificial mask over the TRAIN POOL (observed cells
minus the frozen held-out VAL set), composed by the four-category cell-share
policy; overlapping sliding windows then slice it. Early stopping uses the VAL
cells (hidden from the model's input, never trained on), so the stop signal is a
genuine held-out, in-span proxy for the TEST gaps. TEST and VAL truth never
enter any training forward; VAL is restored as context only at inference.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from .data import (
    CATEGORIES,
    DEFAULT_LENGTHS,
    DEFAULT_TRAIN_SHARES,
    Bundle,
    make_X_tilde,
    provenance,
    sample_category_mask,
    window_starts,
)
from .loss import joint_loss
from .model import TwilightModel

_CAT_ABBR = {
    "random": "rand",
    "long-gap-only": "long",
    "co-missing-only": "co",
    "long-gap-co-missing": "long+co",
}


def _slice_batch(
    bundle: Bundle,
    starts: list[int],
    m_eff_g: np.ndarray,
    omega_art_g: np.ndarray,
    device: torch.device,
    T: int,
    codes_g: np.ndarray | None = None,
) -> dict[str, torch.Tensor]:
    """Build a batch by slicing the global masks at the given window starts.

    ``m_eff_g`` = cells visible to the model (input + reconstruction targets);
    ``omega_art_g`` = imputation targets (hidden but observed in reality).
    """
    pos = (np.arange(T) / T).astype(np.float32)
    Xt, Pe, En, Tf, Tg, Oa, Oo = [], [], [], [], [], [], []
    Cc = [] if codes_g is not None else None
    for s in starts:
        sl = slice(s, s + T)
        m_eff = m_eff_g[sl]
        Xn = bundle.X_norm[sl]
        En_ = bundle.E_norm[sl]
        tf = bundle.time_feat[sl].copy()
        tf[:, 4] = pos[: tf.shape[0]]
        Xt.append(make_X_tilde(Xn, En_, m_eff, bundle.is_twin, bundle.pi_a2e))
        Pe.append(provenance(m_eff, bundle.is_twin))
        En.append(En_)
        Tf.append(tf)
        Tg.append(np.nan_to_num(Xn, nan=0.0))
        Oa.append(omega_art_g[sl])
        Oo.append(m_eff)
        if Cc is not None:
            Cc.append(codes_g[sl])

    def t(arr, dt=torch.float32):
        return torch.as_tensor(np.stack(arr), dtype=dt, device=device)

    out = {
        "X_tilde": t(Xt),
        "P_eff": torch.as_tensor(np.stack(Pe), dtype=torch.long, device=device),
        "E_norm": t(En),
        "TF": t(Tf),
        "target": t(Tg),
        "omega_art": torch.as_tensor(np.stack(Oa), device=device),
        "omega_obs": torch.as_tensor(np.stack(Oo), device=device),
    }
    if Cc is not None:
        out["cat"] = torch.as_tensor(np.stack(Cc), dtype=torch.long, device=device)
    return out


def _param_groups(model: nn.Module, wd: float) -> list[dict]:
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if (
            p.ndim <= 1
            or "emb" in name
            or "ln_" in name
            or "norm" in name.lower()
            or "dgab" in name  # DGAB biases are not weight-decayed (Section 6)
        ):
            no_decay.append(p)
        else:
            decay.append(p)
    return [
        {"params": decay, "weight_decay": wd},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def train(bundle: Bundle, hp: dict, device: torch.device) -> TwilightModel:
    seed = int(hp.get("seed", 0))
    torch.manual_seed(seed)
    np.random.seed(seed)

    T = int(hp["window_len"])
    stride = int(hp["stride_train"])
    batch = int(hp["batch_size"])

    M = bundle.M
    VAL = bundle.VAL
    pool = M & ~VAL  # observed cells the model may train on

    train_starts = window_starts(bundle.T, T, stride)  # overlapping
    val_starts = window_starts(
        bundle.T, T, T
    )  # non-overlapping: score each VAL cell once

    model = TwilightModel(
        D=bundle.D,
        D_e=bundle.D_e,
        h=int(hp["h"]),
        L=int(hp["num_layers"]),
        H=int(hp["num_heads"]),
        ffn_dim=int(hp["h"]) * int(hp["ffn_expansion"]),
        dropout=float(hp["dropout"]),
        is_twin=torch.as_tensor(bundle.is_twin),
        pi_e2a=torch.as_tensor(bundle.pi_e2a),
        pi_a2e=torch.as_tensor(bundle.pi_a2e),
        temporal_diag_mask=bool(hp.get("temporal_diag_mask", True)),
        n_positions=T,
        R=torch.as_tensor(bundle.R),
        dgab=str(hp.get("dgab", "on")),
        b_twin=float(hp.get("b_twin", 2.0)),
        b_rel=float(hp.get("b_rel", 1.0)),
        gate=str(hp.get("gate", "on")),
        alpha=float(hp.get("alpha", 0.5)),
        w_gate_init=float(hp.get("w_gate_init", 4.0)),
        b_gate_init=float(hp.get("b_gate_init", -2.0)),
        frozen_era5=bool(hp.get("frozen_era5", False)),
    ).to(device)

    # Validation batches (fixed across epochs): VAL cells hidden from the input,
    # scored as the imputation targets. Non-overlapping windows cover the record
    # once. carries per-cell category codes for the per-category VAL readout.
    m_eff_val = M & ~VAL
    val_batches = [
        _slice_batch(
            bundle,
            val_starts[k : k + batch],
            m_eff_val,
            VAL,
            device,
            T,
            codes_g=bundle.VAL_codes,
        )
        for k in range(0, len(val_starts), batch)
    ]

    opt = torch.optim.AdamW(
        _param_groups(model, float(hp["weight_decay"])),
        lr=float(hp["lr"]),
        betas=(0.9, 0.999),
    )
    epochs = int(hp["epochs"])
    steps_per_epoch = max(1, math.ceil(len(train_starts) / batch))
    total_steps = epochs * steps_per_epoch
    warmup = max(1, min(int(hp.get("warmup_steps", 100)), total_steps // 5 or 1))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        prog = min(1.0, (step - warmup) / max(1, total_steps - warmup))
        return 0.5 * (1 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    rng = np.random.default_rng(seed)

    train_budget = int(round(float(hp["train_frac"]) * int(M.sum())))
    train_shares = hp.get("train_shares") or DEFAULT_TRAIN_SHARES
    train_lengths = hp.get("train_lengths") or DEFAULT_LENGTHS

    best_val = float("inf")
    best_state = None
    patience = int(hp.get("patience", 10))  # unified with the pypots baselines
    bad = 0
    lam = float(hp["lambda_obs"])
    per_var = bool(hp.get("loss_per_variable", False))
    huber_delta = float(hp.get("huber_delta", 0.0))
    log_every = int(hp.get("log_every", 10))  # epochs between val prints (1 = every)

    for epoch in range(epochs):
        model.train()
        # One fresh global artificial mask over the pool, sliced by the windows.
        A, _ = sample_category_mask(
            pool, train_budget, train_shares, train_lengths, rng
        )
        m_eff = M & ~VAL & ~A
        order = rng.permutation(len(train_starts))
        for k in range(math.ceil(len(train_starts) / batch)):
            sel = order[k * batch : (k + 1) * batch]
            if sel.size == 0:
                continue
            mb = _slice_batch(
                bundle, [train_starts[i] for i in sel], m_eff, A, device, T
            )
            # Skip a batch with no supervised cell (grad-less constant loss).
            if not bool(mb["omega_art"].any() or mb["omega_obs"].any()):
                continue
            X_hat = model(mb["X_tilde"], mb["P_eff"], mb["E_norm"], mb["TF"])
            loss, _, _ = joint_loss(
                X_hat,
                mb["target"],
                mb["omega_art"],
                mb["omega_obs"],
                lam,
                per_variable=per_var,
                huber_delta=huber_delta,
            )
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

        val, per_cat = _validate(model, val_batches)
        if val < best_val - 1e-6:
            best_val, bad = val, 0
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
        else:
            bad += 1
        if (epoch + 1) % log_every == 0 or epoch == 0:
            cats = "  ".join(
                f"{_CAT_ABBR[c]}={per_cat[c]:.3f}"
                if per_cat[c] is not None
                else f"{_CAT_ABBR[c]}=--"
                for c in CATEGORIES
            )
            print(
                f"  epoch {epoch + 1:3d}/{epochs}  val={val:.4f} best={best_val:.4f}  [{cats}]"
            )
        if bad >= patience:
            print(f"  early stop at epoch {epoch + 1} (best val={best_val:.4f})")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


@torch.no_grad()
def _validate(model, val_batches: list[dict[str, torch.Tensor]]) -> tuple[float, dict]:
    """Plain MSE over the held-out VAL cells (independent of training-loss options
    so the stop metric tracks the reported RMSE), plus per-category VAL RMSE."""
    model.eval()
    sse, cnt = 0.0, 0
    csse = [0.0] * len(CATEGORIES)
    ccnt = [0] * len(CATEGORIES)
    for mb in val_batches:
        X_hat = model(mb["X_tilde"], mb["P_eff"], mb["E_norm"], mb["TF"])
        m = mb["omega_art"].float()
        se = (X_hat - mb["target"]) ** 2 * m
        sse += float(se.sum())
        cnt += int(m.sum())
        cat = mb["cat"]
        for c in range(len(CATEGORIES)):
            sel = cat == c
            n = int(sel.sum())
            if n:
                csse[c] += float(se[sel].sum())
                ccnt[c] += n
    per_cat = {
        CATEGORIES[c]: (math.sqrt(csse[c] / ccnt[c]) if ccnt[c] else None)
        for c in range(len(CATEGORIES))
    }
    return sse / max(cnt, 1), per_cat
