"""SAITS baseline (temporal + cross-variable signals only), via PyPOTS.

Thin wrapper around ``pypots.imputation.SAITS``. SAITS is a pure multivariate
time-series imputer: it does NOT use external reanalysis, so this baseline runs
on the AWS variables alone and ignores ``era5`` / ``twin``. It is the natural
two-signal reference against Twilight's third (reanalysis-twin) signal.

Shares the windowed-inference pipeline (standardize -> window -> fit with an
early-stopping val split -> sliding infer -> overlap-average; see
method/_pypots_window.py). Implements the shared method interface (see
method/__init__.py).
"""

from __future__ import annotations

import pandas as pd
from pypots.imputation import SAITS

from method._pypots_window import windowed_impute

DEFAULTS: dict = {
    "window_len": 720,
    "stride_train": 168,
    "stride_infer": 360,
    "n_layers": 2,
    "d_model": 64,
    "n_heads": 4,
    "d_ffn": 128,
    "dropout": 0.1,
    "batch_size": 8,
    "epochs": 80,
    "patience": 10,
    "val_frac": 0.1,
    "device": "cpu",
    "seed": 0,
}


def _build(n_steps: int, n_features: int, hp: dict) -> SAITS:
    d_model, n_heads = int(hp["d_model"]), int(hp["n_heads"])
    return SAITS(
        n_steps=n_steps,
        n_features=n_features,
        n_layers=int(hp["n_layers"]),
        d_model=d_model,
        n_heads=n_heads,
        d_k=d_model // n_heads,
        d_v=d_model // n_heads,
        d_ffn=int(hp["d_ffn"]),
        dropout=float(hp["dropout"]),
        batch_size=int(hp["batch_size"]),
        epochs=int(hp["epochs"]),
        patience=int(hp["patience"]) if hp.get("patience") else None,
        device=str(hp["device"]),
        saving_path=None,
        verbose=False,
    )


def impute(
    gappy: pd.DataFrame,
    era5: pd.DataFrame,
    *,
    aws_variables: list[str],
    era5_variables: list[str],
    twin: dict[str, str],
    hparams: dict | None = None,
) -> pd.DataFrame:
    hp = {**DEFAULTS, **(hparams or {})}
    return windowed_impute(gappy, aws_variables, hp, _build)
