"""Collect accuracy from already-saved experiment outputs -- NO model re-run.

Each ``run_all`` / ``run_experiment`` run writes ``<output_dir>/metrics_<method>.json``
(the per-variable report from ``evaluation.metrics.evaluate``: overall + per
missing-pattern category + per gap-length bucket, each with raw ``rmse``/``mae``
and normalized ``nrmse_pct``/``nmae_pct``). This script reads those JSONs across
the experiment configs and writes one tidy long-format CSV plus summary tables,
so accuracy can be sliced any way (per-dataset overall / per-attribute /
per-missing-pattern) without re-running the experiments.

Tidy CSV columns: dataset, method, variable, scope, n, rmse, mae, nrmse_pct, nmae_pct
  - scope = "overall" or one of the four pattern categories.
  - variable = "__mean__" rows hold the across-variable mean of nrmse_pct/nmae_pct
    (the dataset-level number; raw rmse/mae are left blank there since units differ).

Usage:
    uv run python -m evaluation.collect_accuracy            # the 5 paper datasets
    uv run python -m evaluation.collect_accuracy evaluation/experiment.kan_b_seb.toml ...
"""

from __future__ import annotations

import json
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import GAP_CATEGORIES

# (label, config path) for the 5 finalized paper datasets.
DEFAULT_CONFIGS = [
    ("PROMICE-long", "evaluation/experiment.lyn_l_tprh.toml"),
    ("PROMICE-mid", "evaluation/experiment.kan_b_trad.toml"),
    ("PROMICE-short", "evaluation/experiment.kpc_u_radflux.toml"),
    ("IMAU-long", "evaluation/experiment.s5_seb9.toml"),
    ("IMAU-short", "evaluation/experiment.s21_seb10alb.toml"),
]
_SCOPES = ["overall", *GAP_CATEGORIES]


def _entry_metrics(d: dict | None) -> dict:
    if not d:
        return {k: np.nan for k in ("n", "rmse", "mae", "nrmse_pct", "nmae_pct")}
    return {k: d.get(k, np.nan) for k in ("n", "rmse", "mae", "nrmse_pct", "nmae_pct")}


def _rows_for_run(dataset: str, method: str, model: dict) -> list[dict]:
    aws_vars = [k for k in model if not k.startswith("_")]
    rows: list[dict] = []
    for v in aws_vars:
        e = model[v]
        for scope in _SCOPES:
            src = e if scope == "overall" else e["by_category"].get(scope)
            rows.append(
                {
                    "dataset": dataset,
                    "method": method,
                    "variable": v,
                    "scope": scope,
                    **_entry_metrics(src),
                }
            )
    # across-variable dataset-level means (only the normalized metrics are unit-free)
    for scope in _SCOPES:
        vals = [r for r in rows if r["scope"] == scope and r["variable"] in aws_vars]
        rows.append(
            {
                "dataset": dataset,
                "method": method,
                "variable": "__mean__",
                "scope": scope,
                "n": np.nansum([r["n"] for r in vals]),
                "rmse": np.nan,
                "mae": np.nan,
                "nrmse_pct": float(np.nanmean([r["nrmse_pct"] for r in vals])),
                "nmae_pct": float(np.nanmean([r["nmae_pct"] for r in vals])),
            }
        )
    return rows


def collect(configs: list[tuple[str, str]]) -> pd.DataFrame:
    rows: list[dict] = []
    for label, cfg_path in configs:
        cfg = tomllib.load(open(cfg_path, "rb"))
        out_dir = Path(cfg["data"]["output_dir"])
        for method in cfg["methods"]:
            mpath = out_dir / f"metrics_{method}.json"
            if not mpath.exists():
                print(f"  MISSING {mpath} (run the experiment first)", file=sys.stderr)
                continue
            report = json.loads(mpath.read_text())
            if "model" not in report:  # timed out / did not finish
                print(
                    f"  SKIP {mpath}: status={report.get('status', 'no model')}",
                    file=sys.stderr,
                )
                continue
            rows += _rows_for_run(label, method, report["model"])
    return pd.DataFrame(rows)


def _pivot_print(df: pd.DataFrame, scope: str, title: str) -> None:
    sub = df[(df["scope"] == scope) & (df["variable"] == "__mean__")]
    if sub.empty:
        return
    print(f"\n=== {title} (across-variable mean NRMSE%) ===")
    print(
        sub.pivot(index="dataset", columns="method", values="nrmse_pct")
        .round(2)
        .to_string()
    )


def main(argv: list[str]) -> int:
    configs = [(Path(p).stem, p) for p in argv] if argv else DEFAULT_CONFIGS
    df = collect(configs)
    if df.empty:
        print("No metrics found.", file=sys.stderr)
        return 1
    out = Path("evaluation/output/accuracy_tidy.csv")
    df.to_csv(out, index=False)
    print(f"wrote tidy accuracy table -> {out}  ({len(df)} rows)")

    _pivot_print(df, "overall", "PER-DATASET OVERALL")
    for cat in GAP_CATEGORIES:
        _pivot_print(df, cat, f"MISSING-PATTERN = {cat}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
