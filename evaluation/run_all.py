"""Run several methods on the same data and print a consolidated comparison.

The config is a single TOML with a ``methods`` list plus the shared ``[data]``
and ``[problem]`` tables; per-method hyperparameters go in a ``[<method>]``
table (same keys the single-method configs use).

Usage:
    uv run python -m evaluation.run_all evaluation/experiment.lyn_l_tprh.smoke.toml
"""

from __future__ import annotations

import sys
import tomllib

from . import metrics
from .run_experiment import run


def main(config_path: str) -> None:
    with open(config_path, "rb") as f:
        cfg = tomllib.load(f)

    methods = cfg["methods"]
    aws_variables = cfg["problem"]["aws_variables"]

    reports = {name: run({**cfg, "method": name}) for name in methods}
    _print_table(reports, methods, aws_variables)


_CAT_HEADERS = {
    "random": "random",
    "long-gap-only": "long-only",
    "co-missing-only": "co-only",
    "long-gap-co-missing": "long+co",
}


def _cell(entry: dict | None) -> str:
    return f"{entry['rmse']:.3f}" if entry else "n/a"


def _print_table(reports: dict, methods: list[str], aws_variables: list[str]) -> None:
    cats = metrics.GAP_CATEGORIES
    print("\n" + "=" * 78)
    print(
        f"CONSOLIDATED RMSE by missingness regime  "
        f"(long := run > {metrics.SHORT_GAP_MAX}h, co := all AWS vars missing)"
    )
    for v in aws_variables:
        print(f"\n  variable: {v}")
        header = f"    {'method':14s}{'overall':>11s}" + "".join(
            f"{_CAT_HEADERS[c]:>12s}" for c in cats
        )
        print(header)
        for name in methods:
            rep = reports[name]
            if "model" not in rep:  # timed out / did not finish
                print(f"    {name:14s}{rep.get('status', 'n/a').upper():>11s}")
                continue
            m = rep["model"][v]
            row = f"    {name:14s}{_cell(m):>11s}" + "".join(
                f"{_cell(m['by_category'][c]):>12s}" for c in cats
            )
            print(row)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("usage: python -m evaluation.run_all <config.toml>")
        raise SystemExit(2)
    main(sys.argv[1])
