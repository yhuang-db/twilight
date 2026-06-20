"""Twilight-lite: twilight without reanalysis downscaling (ablation baseline).

Validates the "downscale-first, impute-next" design. The reanalysis (ERA5)
stream is *frozen*: ERA5 tokens are a fixed exogenous condition, used only as
the keys/values of the forward-prediction (reanalysis imputation) attention.
There is no backward calibration (reanalysis downscaling) and no reanalysis
FFN, so every block updates the AWS stream only and the ERA5 twin is never
refined -- a one-way ERA5 -> AWS model.

This is exactly twilight with ``frozen_era5=True`` pinned on, exposed as its own
method name so the evaluation harness scores it as a separate baseline row
(``method.twilight_lite``; TOML ``[twilight_lite]`` table). Mirror the
``[twilight]`` hyperparameters for a clean ablation -- the frozen reanalysis
stream is the only intended difference, and it is enforced here in code.
"""

from __future__ import annotations

import pandas as pd

from method.twilight import impute as _impute


def impute(
    gappy: pd.DataFrame,
    era5: pd.DataFrame,
    *,
    aws_variables: list[str],
    era5_variables: list[str],
    twin: dict[str, str],
    hparams: dict | None = None,
) -> pd.DataFrame:
    """``method.twilight.impute`` with the reanalysis stream frozen (no
    downscaling / backward calibration, no reanalysis FFN). ``frozen_era5`` is
    forced on regardless of ``hparams`` -- that is what makes this the lite
    variant."""
    hp = {**(hparams or {}), "frozen_era5": True}
    return _impute(
        gappy,
        era5,
        aws_variables=aws_variables,
        era5_variables=era5_variables,
        twin=twin,
        hparams=hp,
    )
