"""ImputeFormerConcat baseline: naive concat of ERA5 into the feature set.

Concatenates the ERA5 twin columns as extra channels alongside the AWS
variables and runs ImputeFormer on the joint matrix, then returns the
imputation for the AWS variables only. This routes the reanalysis signal
through ImputeFormer's spatiotemporal attention as just another peer variable
-- the "naive concat" reference the Twilight paper contrasts against its
asymmetric, residual twin design.

Reuses method.imputeformer unchanged: the ERA5 columns are passed as ordinary
AWS features. Implements the shared method interface (see method/__init__.py).
"""

from __future__ import annotations

import pandas as pd

from method import imputeformer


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

    # Treat the ERA5 columns as ordinary (always-observed) features.
    imputed = imputeformer.impute(
        augmented,
        era5,
        aws_variables=aws_variables + era5_variables,
        era5_variables=[],
        twin={},
        hparams=hparams,
    )
    return imputed[["time", *aws_variables]]
