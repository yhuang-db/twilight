"""CSDI baseline (temporal + cross-variable signals only), via PyPOTS.

Thin wrapper around ``pypots.imputation.CSDI`` (conditional score-based
diffusion, Tashiro et al. NeurIPS 2021). Like SAITS it is a pure multivariate
time-series imputer: it does NOT use external reanalysis, so it runs on the AWS
variables alone and ignores ``era5`` / ``twin``.

CSDI is probabilistic: ``predict`` draws ``n_sampling_times`` samples per cell;
the shared pipeline reduces them to a per-cell median (see
method/_pypots_window.py). Implements the shared method interface (see
method/__init__.py).
"""

from __future__ import annotations

import pandas as pd
from pypots.imputation import CSDI

from method._pypots_window import windowed_impute

DEFAULTS: dict = {
    "window_len": 720,
    "stride_train": 168,
    "stride_infer": 360,
    "n_layers": 2,
    "n_heads": 4,
    "n_channels": 64,
    "d_time_embedding": 64,
    "d_feature_embedding": 16,
    "d_diffusion_embedding": 64,
    "n_diffusion_steps": 50,
    "n_sampling_times": 1,
    "batch_size": 8,
    "epochs": 80,
    "patience": 10,
    "val_frac": 0.1,
    "device": "cpu",
    "seed": 0,
}


def _build(n_steps: int, n_features: int, hp: dict) -> CSDI:
    return CSDI(
        n_steps=n_steps,
        n_features=n_features,
        n_layers=int(hp["n_layers"]),
        n_heads=int(hp["n_heads"]),
        n_channels=int(hp["n_channels"]),
        d_time_embedding=int(hp["d_time_embedding"]),
        d_feature_embedding=int(hp["d_feature_embedding"]),
        d_diffusion_embedding=int(hp["d_diffusion_embedding"]),
        n_diffusion_steps=int(hp["n_diffusion_steps"]),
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
    return windowed_impute(
        gappy,
        aws_variables,
        hp,
        _build,
        predict_kwargs={"n_sampling_times": int(hp["n_sampling_times"])},
    )
