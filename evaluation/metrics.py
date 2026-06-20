"""Imputation accuracy metrics, scored against ground truth.

Targets are exactly the cells missing in the gappy input but known in truth.
RMSE/MAE are in physical units; ``nrmse_pct``/``nmae_pct`` express the same
error as a percentage of the full-series range (max-min) of each variable, so
errors are comparable across variables and unaffected by units or offset (e.g.
t_u crossing 0 degC). Includes simple reference baselines (raw ERA5 anchor for
twinned variables; per-variable linear interpolation) so the model's lift is
interpretable.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

GAP_BUCKETS = [(0, 6), (6, 72), (72, 720), (720, np.inf)]

# Threshold (in timesteps/hours) splitting short gaps from long gaps.
SHORT_GAP_MAX = 72

# Missingness regimes, by (co-missing?, long?). Co-missing := all AWS variables
# missing at a timestep; long := the cell's consecutive-missing run > SHORT_GAP_MAX.
GAP_CATEGORIES = ["random", "long-gap-only", "co-missing-only", "long-gap-co-missing"]


def _rmse_mae(pred: np.ndarray, true: np.ndarray, scale: float | None = None) -> dict:
    err = pred - true
    out = {
        "n": int(err.size),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
    }
    if scale:  # range-normalized error, as a % of the full-series span (max-min)
        out["nrmse_pct"] = 100.0 * out["rmse"] / scale
        out["nmae_pct"] = 100.0 * out["mae"] / scale
    return out


def _check_aligned(frames: dict[str, pd.DataFrame]) -> None:
    """All metrics index rows positionally, so the frames must share the exact
    same time axis; a method that drops or reorders rows would otherwise be
    scored against the wrong truth values silently."""
    items = list(frames.items())
    ref_name, ref = items[0]
    ref_time = ref["time"].to_numpy()
    for name, df in items[1:]:
        if len(df) != len(ref) or not np.array_equal(df["time"].to_numpy(), ref_time):
            raise ValueError(
                f"'{name}' is not row-aligned with '{ref_name}' "
                f"({len(df)} vs {len(ref)} rows); metrics require identical time axes"
            )


def _label_array(
    segments: pd.DataFrame, time: np.ndarray, aws_variables: list[str]
) -> dict[str, np.ndarray]:
    """Per-variable category label for every timestep, read from the injection
    manifest (label-driven scoring): each injected segment carries its intended
    category, so categories are exact rather than re-inferred from gap structure.
    """
    tidx = pd.DatetimeIndex(time)
    starts = tidx.get_indexer(pd.DatetimeIndex(segments["start_time"]))
    ends = tidx.get_indexer(pd.DatetimeIndex(segments["end_time"]))
    labels = {v: np.full(len(tidx), "", dtype=object) for v in aws_variables}
    for s, e, cat, vstr in zip(
        starts, ends, segments["category"], segments["variables"]
    ):
        if s < 0 or e < 0:
            continue
        for v in str(vstr).split("+"):
            if v in labels:
                labels[v][s : e + 1] = cat
    return labels


def _gap_run_lengths(missing: np.ndarray) -> np.ndarray:
    """For each index, the length of the consecutive-missing run it belongs to
    (0 where observed)."""
    out = np.zeros(len(missing), dtype=np.int64)
    i, n = 0, len(missing)
    while i < n:
        if missing[i]:
            j = i
            while j < n and missing[j]:
                j += 1
            out[i:j] = j - i
            i = j
        else:
            i += 1
    return out


def evaluate(
    imputed: pd.DataFrame,
    truth: pd.DataFrame,
    gappy: pd.DataFrame,
    aws_variables: list[str],
    segments: pd.DataFrame | None = None,
) -> dict:
    """Per-variable accuracy on the gap positions, overall and bucketed by gap
    length. When ``segments`` (the injection manifest) is given, the four
    missing-pattern categories are taken from the recorded segment labels
    (label-driven, exact); otherwise they are inferred from gap structure."""
    _check_aligned({"imputed": imputed, "truth": truth, "gappy": gappy})
    idx = imputed["time"].to_numpy()
    co_missing = gappy[aws_variables].isna().all(axis=1).to_numpy()
    labels = (
        _label_array(segments, idx, aws_variables) if segments is not None else None
    )
    res: dict = {}
    for v in aws_variables:
        miss = gappy[v].isna().to_numpy()
        target = miss & truth[v].notna().to_numpy()
        pred = imputed[v].to_numpy()[target]
        true = truth[v].to_numpy()[target]
        # Fixed per-variable normalizer for the percentage metrics: the span of
        # the full truth series (robust to t_u crossing 0; shared across regimes
        # so they stay comparable).
        scale = float(np.nanmax(truth[v].to_numpy()) - np.nanmin(truth[v].to_numpy()))
        entry = _rmse_mae(pred, true, scale)
        entry["range"] = scale

        run_len = _gap_run_lengths(miss)[target]

        # Primary split: short gaps (<= SHORT_GAP_MAX) vs long gaps (> SHORT_GAP_MAX).
        short_sel = run_len <= SHORT_GAP_MAX
        entry["short_gap"] = (
            _rmse_mae(pred[short_sel], true[short_sel], scale)
            if short_sel.any()
            else None
        )
        entry["long_gap"] = (
            _rmse_mae(pred[~short_sel], true[~short_sel], scale)
            if (~short_sel).any()
            else None
        )

        # Four missingness categories. Label-driven from the manifest when
        # available, else inferred from (co-missing?, long?) gap structure.
        if labels is not None:
            cat_v = labels[v][target]
            sels = {c: (cat_v == c) for c in GAP_CATEGORIES}
        else:
            co = co_missing[target]
            long = ~short_sel
            sels = {
                "random": ~co & ~long,
                "long-gap-only": ~co & long,
                "co-missing-only": co & ~long,
                "long-gap-co-missing": co & long,
            }
        entry["by_category"] = {
            c: (_rmse_mae(pred[s], true[s], scale) if s.any() else None)
            for c, s in sels.items()
        }

        buckets = {}
        for lo, hi in GAP_BUCKETS:
            sel = (run_len > lo) & (run_len <= hi)
            label = f"{lo}-{'inf' if hi == np.inf else int(hi)}h"
            buckets[label] = (
                _rmse_mae(pred[sel], true[sel], scale) if sel.any() else None
            )
        entry["by_gap_length"] = buckets
        res[v] = entry
    res["_n_timesteps"] = len(idx)
    return res


def baselines(
    truth: pd.DataFrame,
    gappy: pd.DataFrame,
    era5: pd.DataFrame,
    aws_variables: list[str],
    twin: dict[str, str],
) -> dict:
    """Reference RMSE/MAE on gap positions for naive strategies."""
    _check_aligned({"truth": truth, "gappy": gappy, "era5": era5})
    a2e = {a: e for e, a in twin.items()}
    out: dict = {}
    for v in aws_variables:
        miss = gappy[v].isna().to_numpy()
        target = miss & truth[v].notna().to_numpy()
        true = truth[v].to_numpy()[target]
        scale = float(np.nanmax(truth[v].to_numpy()) - np.nanmin(truth[v].to_numpy()))
        entry: dict = {}

        interp = (
            gappy[v].interpolate(method="linear", limit_direction="both").to_numpy()
        )
        entry["linear_interp"] = _rmse_mae(interp[target], true, scale)

        if v in a2e:  # twinned -> raw ERA5 anchor baseline
            anchor = era5[a2e[v]].to_numpy()[target]
            entry["era5_anchor"] = _rmse_mae(anchor, true, scale)
        out[v] = entry
    return out
