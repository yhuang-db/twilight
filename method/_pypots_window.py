"""Shared windowed-inference pipeline for PyPOTS multivariate imputers.

The PyPOTS baselines (SAITS, BRITS, CSDI, ImputeFormer, HELIX, ...) are all
pure multivariate time-series imputers: they consume a batch of fixed-length
windows and ignore external reanalysis (``era5`` / ``twin``). They only differ
in the model class and its constructor arguments.

This module factors out everything those wrappers share -- per-feature
standardization on observed cells, cutting the single long AWS series into
sliding windows, fitting, then sliding-window inference with overlap averaging
-- behind a ``build_model`` callback. Each method package supplies just its
DEFAULTS and a one-line model constructor (see method/saits, method/brits, ...).

When a model is built with ``patience`` set (early stopping on), the helper also
carves an early-stopping validation set out of the training windows -- PyPOTS
does not split for you -- by hiding extra cells via a hybrid of block + random
(MCAR) masking (pygrinder), matching the random / long-gap / co-missing regimes
the experiments score.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
import pygrinder


def _window_starts(n: int, win: int, stride: int) -> list[int]:
    if n <= win:
        return [0]
    starts = list(range(0, n - win + 1, stride))
    if starts[-1] != n - win:
        starts.append(n - win)
    return starts


def _windows(series: np.ndarray, win: int, stride: int) -> np.ndarray:
    """(T, D) -> (n_windows, win, D)."""
    return np.stack(
        [series[s : s + win] for s in _window_starts(len(series), win, stride)]
    )


def _train_val_split(windows: np.ndarray, hp: dict) -> tuple[dict, dict | None]:
    """Hold out a tail slice as an early-stopping validation set for fit().

    Returns ``(train_set, val_set)``. When the model has no ``patience`` (early
    stopping off) or there are too few windows, ``val_set`` is None and every
    window trains. Otherwise the last ``val_frac`` of windows become the val set:
    extra cells are hidden with a hybrid of block + random (MCAR) masking, with
    the originals kept as ``X_ori`` so PyPOTS scores reconstruction on exactly
    those held-out cells.
    """
    patience = hp.get("patience")
    val_frac = float(hp.get("val_frac", 0.1))
    if not patience or val_frac <= 0 or len(windows) < 3:
        return {"X": windows}, None

    n_val = max(1, int(round(len(windows) * val_frac)))
    val_ori = windows[-n_val:]
    train = windows[:-n_val]
    d = val_ori.shape[2]
    val_x = pygrinder.block_missing(
        val_ori,
        factor=float(hp.get("val_block_factor", 0.1)),
        block_len=int(hp.get("val_block_len", 24)),
        block_width=min(int(hp.get("val_block_width", d)), d),
    )
    val_x = pygrinder.mcar(val_x, p=float(hp.get("val_mcar_p", 0.1)))
    return {"X": train}, {"X": val_x, "X_ori": val_ori}


def windowed_impute(
    gappy: pd.DataFrame,
    aws_variables: list[str],
    hp: dict,
    build_model: Callable[[int, int, dict], object],
    predict_kwargs: dict | None = None,
) -> pd.DataFrame:
    """Standardize -> window -> fit -> sliding infer -> overlap-average.

    ``build_model(n_steps, n_features, hp)`` returns an unfitted PyPOTS imputer.
    ``predict_kwargs`` is forwarded to ``model.predict`` (e.g. CSDI's
    ``n_sampling_times``). Probabilistic models (e.g. CSDI) whose ``predict``
    returns an extra sampling axis are reduced by the per-cell median. Only
    originally-missing cells are filled; observed cells are passed through
    unchanged.
    """
    np.random.seed(int(hp["seed"]))

    g = gappy.set_index("time")[aws_variables]
    X = g.to_numpy(dtype=np.float64)  # (T, D), NaN at missing
    T_total, D = X.shape
    win = int(hp["window_len"])

    # Standardize per feature on observed cells (NaN preserved).
    mu = np.nanmean(X, axis=0)
    sigma = np.nanstd(X, axis=0) + 1e-6
    Xn = (X - mu) / sigma

    model = build_model(win, D, hp)
    train_windows = _windows(Xn, win, int(hp["stride_train"])).astype(np.float32)
    train_set, val_set = _train_val_split(train_windows, hp)
    if val_set is not None:
        model.fit(train_set, val_set)
    else:
        model.fit(train_set)

    # Sliding-window inference with overlap averaging.
    starts = _window_starts(T_total, win, int(hp["stride_infer"]))
    infer_windows = np.stack([Xn[s : s + win] for s in starts]).astype(np.float32)
    pred = model.predict({"X": infer_windows}, **(predict_kwargs or {}))
    imp = np.asarray(pred["imputation"])
    if imp.ndim == 4:  # probabilistic (e.g. CSDI): (n_win, n_samples, win, D)
        imp = np.median(imp, axis=1)

    pred_sum = np.zeros((T_total, D))
    pred_cnt = np.zeros((T_total, D))
    for k, s in enumerate(starts):
        pred_sum[s : s + win] += imp[k] * sigma + mu  # denormalize
        pred_cnt[s : s + win] += 1.0
    avg = pred_sum / np.maximum(pred_cnt, 1.0)

    M = ~np.isnan(X)
    out = pd.DataFrame(np.where(M, X, avg), columns=aws_variables, index=g.index)
    return out.reset_index()
