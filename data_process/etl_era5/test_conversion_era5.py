"""Verify ERA5 -> AWS conversions against a real PROMICE+ERA5 aligned slice.

Uses ``KAN_B_hour_with_era5.csv`` (produced by ``align_era5.py``), which
contains the full AWS column set plus ERA5 columns ``t2m``, ``sp``,
``ssrd``, ``strd``. For each conversion function whose ERA5 input is
present in that file, this script:

    1. Applies the function to the ERA5 column.
    2. Pairs the result with the corresponding AWS observation column.
    3. Computes mean bias, RMSE, and Pearson correlation on rows where
       both values are finite.
    4. Asserts physically plausible bounds.

ERA5 is a grid-cell hourly value sampled at the nearest cell; it is not
expected to match a point AWS reading exactly. The bounds below are
loose enough to accommodate that gap while still catching unit-conversion
mistakes (which would shift residuals by an order of magnitude or more).

Functions that need ERA5 columns NOT in the current aligned file (``d2m``,
``u10``, ``v10``, ``ssr``, ``str``, ``slhf``, ``sshf``, ``skt``) are
listed as skipped at the end; rerun once those variables are aligned.

Run:
    uv run python data_process/etl_era5/test_conversion_era5.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Allow running this file directly: import the sibling module by bare name.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from conversion_era5 import (  # noqa: E402
    dlr_from_strd,
    dsr_from_ssrd,
    p_aws_from_sp,
    p_i_aws_from_sp,
    t_aws_from_t2m,
)

DATA_PATH = (
    Path(__file__).resolve().parents[1] / "align_era5" / "KAN_B_hour_with_era5.csv"
)

# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #


def _stats(predicted: pd.Series, observed: pd.Series) -> dict[str, float]:
    """Mean bias, RMSE, correlation on the intersection of finite rows."""
    df = pd.concat([predicted, observed], axis=1).dropna()
    df.columns = ["pred", "obs"]
    diff = df["pred"] - df["obs"]
    return {
        "n": len(df),
        "mean_bias": float(diff.mean()),
        "rmse": float(np.sqrt((diff**2).mean())),
        "corr": float(df["pred"].corr(df["obs"])),
        "pred_mean": float(df["pred"].mean()),
        "obs_mean": float(df["obs"].mean()),
    }


def _report(name: str, s: dict[str, float], note: str = "") -> None:
    extra = f"  ({note})" if note else ""
    print(
        f"  {name:32s} n={s['n']:6d}  "
        f"obs={s['obs_mean']:8.3f}  pred={s['pred_mean']:8.3f}  "
        f"bias={s['mean_bias']:+7.3f}  rmse={s['rmse']:6.3f}  "
        f"corr={s['corr']:5.3f}{extra}"
    )


# --------------------------------------------------------------------------- #
# tests
# --------------------------------------------------------------------------- #


def test_t_aws_from_t2m(df: pd.DataFrame) -> None:
    """t2m (K) -> t_u / t_i (degC)."""
    pred = t_aws_from_t2m(df["t2m"])
    for aws_col in ("t_u", "t_i"):
        s = _stats(pred, df[aws_col])
        _report(f"t_aws_from_t2m -> {aws_col}", s)
        assert s["n"] > 1000, f"too few paired rows for {aws_col}"
        assert s["corr"] > 0.95, f"{aws_col}: corr too low ({s['corr']:.3f})"
        assert abs(s["mean_bias"]) < 5.0, (
            f"{aws_col}: bias too large ({s['mean_bias']:+.2f} degC)"
        )
        assert s["rmse"] < 5.0, f"{aws_col}: RMSE too large ({s['rmse']:.2f})"
        # Sanity range: -50 .. +20 degC at KAN_B
        assert pred.dropna().between(-60, 30).all(), "predicted T out of range"


def test_p_aws_from_sp(df: pd.DataFrame) -> None:
    """sp (Pa) -> p_u (hPa)."""
    pred = p_aws_from_sp(df["sp"])
    s = _stats(pred, df["p_u"])
    _report("p_aws_from_sp -> p_u", s, note="bias dominated by elevation diff")
    assert s["n"] > 1000
    assert s["corr"] > 0.95, f"p_u corr too low ({s['corr']:.3f})"
    # Bias mostly reflects the ERA5-grid vs station elevation offset;
    # KAN_B is on the ice sheet so ~50 hPa is plausible, but RMSE around
    # the bias should be small after synoptic variability is removed.
    assert abs(s["mean_bias"]) < 80.0, "p_u bias unexpectedly large"
    residual_rmse = float(np.sqrt(((pred - df["p_u"]) - s["mean_bias"]) ** 2).mean())
    assert residual_rmse < 5.0, (
        f"p_u residual RMSE after de-biasing too large ({residual_rmse:.2f} hPa)"
    )
    assert pred.dropna().between(500, 1100).all(), "predicted p out of range"


def test_p_i_aws_from_sp(df: pd.DataFrame) -> None:
    """sp (Pa) -> p_i (hPa minus 1000)."""
    pred = p_i_aws_from_sp(df["sp"])
    s = _stats(pred, df["p_i"])
    _report("p_i_aws_from_sp -> p_i", s)
    if s["n"] == 0:
        print("    (no overlap with p_i — skipping asserts)")
        return
    assert s["corr"] > 0.95
    # p_i = sp/100 - 1000, so the offset relative to p_u-1000 should be ~0
    p_u_off = p_aws_from_sp(df["sp"]) - 1000.0
    s2 = _stats(p_u_off, df["p_i"])
    assert abs(s2["mean_bias"] - s["mean_bias"]) < 1e-6


def test_dsr_from_ssrd(df: pd.DataFrame) -> None:
    """ssrd (J m-2 hr-1) -> dsr (W m-2). Compare to both dsr and dsr_cor."""
    pred = dsr_from_ssrd(df["ssrd"])
    for aws_col in ("dsr", "dsr_cor"):
        s = _stats(pred, df[aws_col])
        _report(f"dsr_from_ssrd -> {aws_col}", s)
        if s["n"] == 0:
            print(f"    ({aws_col} has no finite values — skipping asserts)")
            continue
        assert s["n"] > 1000
        # SW comparison is noisier (tilt, clouds, grid averaging); allow
        # lower correlation than for temperature.
        assert s["corr"] > 0.85, f"{aws_col}: corr too low ({s['corr']:.3f})"
        assert abs(s["mean_bias"]) < 60.0, (
            f"{aws_col}: SW bias unexpectedly large ({s['mean_bias']:+.1f})"
        )
        # Predicted SW should be non-negative (within tiny numerical slop)
        assert pred.dropna().min() > -1.0, "predicted SW has large negatives"
        assert pred.dropna().max() < 1500.0, "predicted SW exceeds plausible peak"


def test_dlr_from_strd(df: pd.DataFrame) -> None:
    """strd (J m-2 hr-1) -> dlr (W m-2)."""
    pred = dlr_from_strd(df["strd"])
    s = _stats(pred, df["dlr"])
    _report("dlr_from_strd -> dlr", s)
    assert s["n"] > 1000
    assert s["corr"] > 0.80, f"dlr corr too low ({s['corr']:.3f})"
    assert abs(s["mean_bias"]) < 30.0, (
        f"dlr bias unexpectedly large ({s['mean_bias']:+.1f})"
    )
    assert s["rmse"] < 40.0, f"dlr RMSE unexpectedly large ({s['rmse']:.1f})"
    # Plausible polar-region downwelling LW: ~100-350 W/m2
    pp = pred.dropna()
    assert pp.min() > 50.0 and pp.max() < 450.0, "predicted LW out of range"


SKIPPED_REASON = (
    "needs ERA5 columns not yet in KAN_B_hour_with_era5.csv "
    "(rerun align_era5 with extra variables to enable)"
)
SKIPPED = {
    "t_surf_from_skt": "skt",
    "relative_humidity_water_percent": "d2m",
    "relative_humidity_ice_or_water_percent": "d2m",
    "specific_humidity": "d2m",
    "wind_speed": "u10, v10",
    "wind_direction_met": "u10, v10",
    "upwelling_shortwave": "ssr",
    "upwelling_longwave": "str",
    "surface_latent_heat_flux": "mslhf/slhf",
    "surface_sensible_heat_flux": "msshf/sshf",
}


# --------------------------------------------------------------------------- #
# runner
# --------------------------------------------------------------------------- #


def main() -> int:
    if not DATA_PATH.exists():
        print(f"Input not found: {DATA_PATH}")
        print(
            "Run align_era5.py first to generate the aligned CSV, or update "
            "DATA_PATH in this script."
        )
        return 1

    print(f"Loading {DATA_PATH.name}")
    df = pd.read_csv(DATA_PATH, parse_dates=["time"])
    print(f"  {len(df)} rows  (cols: {len(df.columns)})\n")

    tests = (
        test_t_aws_from_t2m,
        test_p_aws_from_sp,
        test_p_i_aws_from_sp,
        test_dsr_from_ssrd,
        test_dlr_from_strd,
    )

    failures: list[tuple[str, AssertionError]] = []
    for t in tests:
        print(f"[{t.__name__}]")
        try:
            t(df)
        except AssertionError as e:
            failures.append((t.__name__, e))
            print(f"  FAIL: {e}")
        print()

    print(f"Skipped ({SKIPPED_REASON}):")
    for fn, needed in SKIPPED.items():
        print(f"  {fn:42s} needs: {needed}")

    print()
    if failures:
        print(f"FAILED: {len(failures)} test(s)")
        for name, err in failures:
            print(f"  - {name}: {err}")
        return 1
    print(f"PASSED: {len(tests)} test(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
