"""Copy-paste baseline: impute by copying the reanalysis twin into the AWS gap.

Vanilla reference for the twin signal in isolation. For each AWS variable that
has an ERA5 twin, missing cells are filled with the twin's value directly (ERA5
is assumed already in AWS-comparable physical units, as the upstream ETL aligns
e.g. t2m K -> degC). An untwinned AWS variable has no reanalysis counterpart, so
copy-paste cannot impute it; those missing cells are left as NaN.

Implements the shared method interface (see method/__init__.py).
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
    a2e = {a: e for e, a in twin.items()}  # AWS variable -> ERA5 twin variable

    g = gappy.set_index("time")
    e = era5.set_index("time")
    out = g[aws_variables].copy()

    for v in aws_variables:
        if v in a2e:
            twin_vals = e[a2e[v]].reindex(out.index)
            out[v] = out[v].fillna(twin_vals)

    untwinned = [v for v in aws_variables if v not in a2e]
    if untwinned:
        print(f"[copypaste] no twin for {untwinned}; left unimputed (NaN)")

    return out.reset_index()
