"""ImputeFormer baseline (temporal + cross-variable signals only), via PyPOTS.

Thin wrapper around ``pypots.imputation.ImputeFormer`` (low-rankness-induced
transformer, Nie et al. KDD 2024). Like SAITS it is a pure multivariate
time-series imputer: it does NOT use external reanalysis, so it runs on the AWS
variables alone and ignores ``era5`` / ``twin``. Shares the windowed-inference
pipeline (see method/_pypots_window.py); implements the shared method interface
(see method/__init__.py).
"""

from __future__ import annotations

import pandas as pd
from pypots.imputation import ImputeFormer

from method._pypots_window import windowed_impute

DEFAULTS: dict = {
    "window_len": 720,
    "stride_train": 168,
    "stride_infer": 360,
    "n_layers": 2,
    "d_input_embed": 32,
    "d_learnable_embed": 32,
    "d_proj": 32,
    "d_ffn": 128,
    "n_temporal_heads": 4,
    "dropout": 0.1,
    "batch_size": 8,
    "epochs": 80,
    "patience": 10,
    "val_frac": 0.1,
    "device": "cpu",
    "seed": 0,
}


def _build(n_steps: int, n_features: int, hp: dict) -> ImputeFormer:
    return ImputeFormer(
        n_steps=n_steps,
        n_features=n_features,
        n_layers=int(hp["n_layers"]),
        d_input_embed=int(hp["d_input_embed"]),
        d_learnable_embed=int(hp["d_learnable_embed"]),
        d_proj=int(hp["d_proj"]),
        d_ffn=int(hp["d_ffn"]),
        n_temporal_heads=int(hp["n_temporal_heads"]),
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
