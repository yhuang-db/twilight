"""SAITSConcat baseline: naive concatenation of ERA5 into the SAITS feature set.

Concatenates the ERA5 twin columns (e.g. t2m) as extra channels alongside the
AWS variables and runs SAITS on the joint matrix (t_u, ulr, t2m), then returns
the imputation for the AWS variables only. This routes the reanalysis signal
through SAITS's cross-variable attention as just another peer variable -- the
"naive concat" reference the Twilight paper contrasts against its asymmetric,
residual twin design.

Reuses method.saits unchanged: the ERA5 columns are passed as ordinary AWS
features. Implements the shared method interface (see method/__init__.py).
"""

from __future__ import annotations

import pandas as pd

from method import saits


def impute(
    gappy: pd.DataFrame,
    era5: pd.DataFrame,
    *,
    aws_variables: list[str],
    era5_variables: list[str],
    twin: dict[str, str],
    hparams: dict | None = None,
) -> pd.DataFrame:
    g = gappy.set_index("time")[aws_variables]
    e = era5.set_index("time")[era5_variables]
    augmented = g.join(e, how="inner").reset_index()  # time + AWS cols + ERA5 cols

    # Treat the ERA5 columns as ordinary (always-observed) SAITS features.
    imputed = saits.impute(
        augmented,
        era5,
        aws_variables=aws_variables + era5_variables,
        era5_variables=[],
        twin={},
        hparams=hparams,
    )
    return imputed[["time", *aws_variables]]
