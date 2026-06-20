"""Experiment driver: load data, run a method, score against ground truth.

Reads a TOML experiment config, dispatches to ``method.<name>.impute`` (the
shared method interface), then writes the imputed series, a metrics report, and
a comparison plot to the configured output directory.

Usage:
    uv run python -m evaluation.run_experiment evaluation/experiment.example.toml
"""

from __future__ import annotations

import importlib
import json
import signal
import sys
import time
import tomllib
from pathlib import Path

import pandas as pd

from . import metrics
from .plot import plot_comparison


class _ImputeTimeout(Exception):
    """Raised when a method's impute() exceeds the per-method time cap."""


def _load_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["time"])


def run(cfg: dict) -> dict:
    """Run one method (cfg["method"]) end-to-end; write outputs, return report."""
    data = cfg["data"]
    problem = cfg["problem"]
    method_name = cfg["method"]
    aws_variables = problem["aws_variables"]
    era5_variables = problem["era5_variables"]
    twin = problem["twin"]
    hparams = cfg.get(method_name, {})

    out_dir = Path(data["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    gappy = _load_csv(data["gappy"])
    era5 = _load_csv(data["era5"])
    truth = _load_csv(data["truth"])
    segments = (
        pd.read_csv(data["segments"], parse_dates=["start_time", "end_time"])
        if "segments" in data
        else None
    )

    method = importlib.import_module(f"method.{method_name}")
    timeout_sec = int(cfg.get("timeout_sec", 1800))  # per-method cap; 0 disables
    print(f"=== running method '{method_name}' ===")

    timed_out = False

    def _on_alarm(signum, frame):
        nonlocal timed_out
        timed_out = True
        raise _ImputeTimeout()

    use_alarm = hasattr(signal, "SIGALRM") and timeout_sec > 0
    if use_alarm:
        prev_handler = signal.signal(signal.SIGALRM, _on_alarm)
        signal.alarm(timeout_sec)
    t0 = time.perf_counter()
    try:
        imputed = method.impute(
            gappy,
            era5,
            aws_variables=aws_variables,
            era5_variables=era5_variables,
            twin=twin,
            hparams=hparams,
        )
    except Exception:
        # The alarm raises _ImputeTimeout, but some libraries (e.g. pypots) catch
        # it inside their own training loop and re-raise a different error -- so
        # classify by the flag the handler set, not by the exception type. A
        # genuine error (alarm never fired) is re-raised unchanged.
        if not timed_out:
            raise
    finally:
        if use_alarm:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, prev_handler)
    elapsed_sec = time.perf_counter() - t0  # impute (fit+infer) wall-clock

    if timed_out:
        report = {
            "method": method_name,
            "status": "timeout",
            "timeout_sec": timeout_sec,
            "elapsed_sec": round(elapsed_sec, 3),
        }
        (out_dir / f"metrics_{method_name}.json").write_text(
            json.dumps(report, indent=2)
        )
        print(
            f"\n!! '{method_name}' exceeded the {timeout_sec}s (~{timeout_sec // 60} min) "
            f"cap -- killed, DID NOT FINISH; recorded as timeout in "
            f"metrics_{method_name}.json"
        )
        return report

    imputed_path = out_dir / f"imputed_{method_name}.csv"
    imputed.to_csv(imputed_path, index=False)

    report = {
        "method": method_name,
        "elapsed_sec": round(elapsed_sec, 3),
        "model": metrics.evaluate(imputed, truth, gappy, aws_variables, segments),
        "baselines": metrics.baselines(truth, gappy, era5, aws_variables, twin),
    }
    (out_dir / f"metrics_{method_name}.json").write_text(json.dumps(report, indent=2))
    plot_comparison(
        imputed,
        truth,
        gappy,
        aws_variables,
        str(out_dir / f"compare_{method_name}.png"),
    )

    _print_summary(report, aws_variables)
    print(f"\nwrote: {imputed_path}")
    print(f"       {out_dir / f'metrics_{method_name}.json'}")
    print(f"       {out_dir / f'compare_{method_name}.png'}")
    return report


def main(config_path: str) -> None:
    with open(config_path, "rb") as f:
        cfg = tomllib.load(f)
    run(cfg)


def _gap_cell(entry: dict | None) -> str:
    if entry is None:
        return f"{'--':>16s}"
    return f"RMSE={entry['rmse']:7.3f} (n={entry['n']:4d})"


def _print_summary(report: dict, aws_variables: list[str]) -> None:
    if "elapsed_sec" in report:
        print(f"\nimpute time: {report['elapsed_sec']:.1f}s")
    print("\n=== accuracy by missingness regime (physical units) ===")
    print(
        f"  long := run > {metrics.SHORT_GAP_MAX}h; co := all AWS variables missing at t"
    )
    for v in aws_variables:
        m = report["model"][v]
        print(f"  {v:6s}  overall RMSE={m['rmse']:7.3f} (n={m['n']:4d})")
        for c in metrics.GAP_CATEGORIES:
            print(f"      {c:22s} {_gap_cell(m['by_category'][c])}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("usage: python -m evaluation.run_experiment <config.toml>")
        raise SystemExit(2)
    main(sys.argv[1])
