"""Linear interpolation floor baseline (within-series, no training).

The simplest non-trivial imputer: each AWS variable's missing cells are filled
by straight-line interpolation between its own nearest observed neighbours in
time. It uses no reanalysis (ignores ``era5`` / ``twin``) and no cross-variable
signal -- the floor any real method should beat, and the natural reference on
short gaps (a long gap gets a single chord across its whole span, so this
degrades sharply as gaps lengthen).

Interior gaps are interpolated on the time axis; leading/trailing gaps (no
anchor on one side) are filled with the nearest observation so no cell is left
NaN. Implements the shared method interface (see method/__init__.py).
"""

from __future__ import annotations

import pandas as pd


def impute(
    gappy: pd.DataFrame,
    era5: pd.DataFrame,
    *,
    aws_variables: list[str],
    era5_variables: list[str],
    twin: dict[str, str],
    hparams: dict | None = None,
) -> pd.DataFrame:
    g = gappy.set_index("time")
    out = g[aws_variables].copy()
    # time-aware linear interpolation for interior gaps; nearest-fill the ends.
    out = out.interpolate(method="time", limit_direction="both").bfill().ffill()
    return out.reset_index()
