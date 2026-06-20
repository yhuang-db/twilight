"""BRITS baseline (temporal + cross-variable signals only), via PyPOTS.

Thin wrapper around ``pypots.imputation.BRITS`` (bidirectional recurrent
imputation, Cao et al. NeurIPS 2018). Like SAITS it is a pure multivariate
time-series imputer: it does NOT use external reanalysis, so it runs on the AWS
variables alone and ignores ``era5`` / ``twin``. Shares the windowed-inference
pipeline (see method/_pypots_window.py); implements the shared method interface
(see method/__init__.py).
"""

from __future__ import annotations

import pandas as pd
from pypots.imputation import BRITS

from method._pypots_window import windowed_impute

DEFAULTS: dict = {
    "window_len": 720,
    "stride_train": 168,
    "stride_infer": 360,
    "rnn_hidden_size": 64,
    "batch_size": 8,
    "epochs": 80,
    "patience": 10,
    "val_frac": 0.1,
    "device": "cpu",
    "seed": 0,
}


def _build(n_steps: int, n_features: int, hp: dict) -> BRITS:
    return BRITS(
        n_steps=n_steps,
        n_features=n_features,
        rnn_hidden_size=int(hp["rnn_hidden_size"]),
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
