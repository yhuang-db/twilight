"""Comparison plot: truth vs imputation over the gap regions, per variable."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def plot_comparison(
    imputed: pd.DataFrame,
    truth: pd.DataFrame,
    gappy: pd.DataFrame,
    aws_variables: list[str],
    out_path: str,
) -> None:
    t = imputed["time"]
    n = len(aws_variables)
    fig, axes = plt.subplots(n, 1, figsize=(14, 3.2 * n), sharex=True, squeeze=False)

    for ax, v in zip(axes[:, 0], aws_variables):
        miss = gappy[v].isna().to_numpy()
        ax.plot(t, truth[v], color="0.6", lw=0.8, label="truth", zorder=1)
        ax.plot(
            t[~miss],
            gappy[v].to_numpy()[~miss],
            ".",
            ms=2,
            color="tab:blue",
            label="observed",
            zorder=2,
        )
        ax.plot(
            t[miss],
            imputed[v].to_numpy()[miss],
            ".",
            ms=2.5,
            color="tab:red",
            label="imputed",
            zorder=3,
        )
        ax.set_ylabel(v)
        ax.legend(loc="upper right", fontsize=8, markerscale=3)
        ax.grid(alpha=0.2)

    axes[-1, 0].set_xlabel("time")
    fig.suptitle("Twilight imputation vs ground truth", y=0.995)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
