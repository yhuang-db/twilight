"""Twilight: external twin-assisted imputation (method_v14, POC).

Public entry point ``impute`` is the shared method interface the evaluation
driver calls; future baselines under ``method/`` expose the same signature.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from .data import prepare
from .infer import impute_full
from .train import train

DEFAULTS: dict = {
    "h": 64,
    "num_layers": 5,
    "num_heads": 4,
    "ffn_expansion": 4,
    "dropout": 0.1,
    "window_len": 720,
    "stride_train": 168,
    "stride_infer": 360,
    # Masking policy (data.py + train.py): a frozen held-out VAL fraction and a
    # per-epoch global TRAIN-mask fraction (both of observed cells), each split
    # by four-category cell-share with per-category gap-length ranges (hours).
    # short/long boundary = 72h; TRAIN oversamples the hard (d) long-co-missing.
    "val_frac": 0.06,
    "train_frac": 0.10,
    "mask_seed": 0,
    "val_shares": {
        "random": 0.10,
        "long-gap-only": 0.25,
        "co-missing-only": 0.25,
        "long-gap-co-missing": 0.40,
    },
    "train_shares": {
        "random": 0.05,
        "long-gap-only": 0.20,
        "co-missing-only": 0.20,
        "long-gap-co-missing": 0.55,
    },
    "val_lengths": {
        "random": [1, 72],
        "long-gap-only": [73, 336],
        "co-missing-only": [3, 72],
        "long-gap-co-missing": [73, 1440],
    },
    "train_lengths": {
        "random": [1, 72],
        "long-gap-only": [73, 336],
        "co-missing-only": [3, 72],
        "long-gap-co-missing": [73, 1440],
    },
    "temporal_diag_mask": True,  # SAITS diagonal mask: a timestep can't attend to its own filled token
    "dgab": "on",  # "on" (warm-start, learnable) | "off" (zero-init) | "fixed" (frozen)
    "b_twin": 2.0,
    "b_rel": 1.0,
    "relationships": [],  # [[var_a, var_b], ...] domain edges for the DGAB matrix R
    "gate": "on",  # backward-calib gate: "on" (learnable) | "off" | "fixed"
    "alpha": 0.5,  # twin-filled quality score feeding the gate (method_v14 §9.1)
    "w_gate_init": 4.0,
    "b_gate_init": -2.0,
    # Freeze ERA5: no backward calibration + no ERA5 FFN, so ERA5 tokens are a
    # fixed exogenous condition (one-way ERA5 -> AWS). Contamination ablation.
    "frozen_era5": False,
    "lr": 5e-4,
    "weight_decay": 1e-4,
    "batch_size": 8,
    "epochs": 80,
    "patience": 12,
    "warmup_steps": 100,
    "lambda_obs": 1.0,
    "loss_per_variable": False,  # per-variable loss averaging (vs pooled cells)
    "huber_delta": 0.0,  # >0 -> Huber loss delta in normalized units; 0 = MSE
    "seed": 0,
    "device": "auto",
}


def _pick_device(name: str) -> torch.device:
    if name == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def impute(
    gappy: pd.DataFrame,
    era5: pd.DataFrame,
    *,
    aws_variables: list[str],
    era5_variables: list[str],
    twin: dict[str, str],
    hparams: dict | None = None,
) -> pd.DataFrame:
    """Impute the missing cells of ``gappy`` using ERA5 twins.

    Returns a DataFrame with column ``time`` plus ``aws_variables``; observed
    cells are unchanged and missing cells carry the model prediction.
    """
    hp = {**DEFAULTS, **(hparams or {})}
    device = _pick_device(str(hp["device"]))
    print(f"[twilight] device={device}")

    bundle = prepare(
        gappy,
        era5,
        aws_variables,
        era5_variables,
        twin,
        relationships=hp.get("relationships"),
        val_frac=float(hp["val_frac"]),
        val_shares=hp.get("val_shares"),
        val_lengths=hp.get("val_lengths"),
        mask_seed=int(hp.get("mask_seed", 0)),
    )
    print(
        f"[twilight] T={bundle.T} D={bundle.D} D_e={bundle.D_e} "
        f"twinned={[v for v, t in zip(aws_variables, bundle.is_twin) if t]}"
    )
    model = train(bundle, hp, device)
    imputed = impute_full(model, bundle, hp, device)

    out = pd.DataFrame(imputed, columns=aws_variables)
    out.insert(0, "time", bundle.index.to_numpy())
    return out
