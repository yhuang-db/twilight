"""Contamination test: full twilight vs frozen-ERA5 (one-way ERA5 -> AWS).

Trains the same config twice -- the full bidirectional model and a frozen-ERA5
variant (no backward calibration, no ERA5 FFN; ERA5 is a fixed exogenous
condition) -- and scores both. If FROZEN beats FULL (esp. in co-missing), the
AWS -> ERA5 path was contaminating the ERA5; if FULL beats FROZEN, that path is
net beneficial and there is no contamination to gate against.

Usage:
    uv run python -m evaluation.contamination_test \
        evaluation/experiment.kan_b_seb_2twin.toml \
        [--out evaluation/output/contamination_2twin] [--seed 0] [--epochs N]
"""

from __future__ import annotations

import argparse
import json
import tomllib
from pathlib import Path

import pandas as pd

from method.twilight import impute

from . import metrics


def _load(p: str) -> pd.DataFrame:
    return pd.read_csv(p, parse_dates=["time"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--out", default="evaluation/output/contamination")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=None)
    args = ap.parse_args()

    cfg = tomllib.load(open(args.config, "rb"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    P, D = cfg["problem"], cfg["data"]
    aws = P["aws_variables"]
    truth, gappy, era5 = _load(D["truth"]), _load(D["gappy"]), _load(D["era5"])
    seg = pd.read_csv(D["segments"], parse_dates=["start_time", "end_time"])

    base = {**cfg.get("twilight", {}), "seed": args.seed}
    if args.epochs is not None:
        base["epochs"] = args.epochs

    rep: dict[str, dict] = {}
    for name, frozen in (("full", False), ("frozen", True)):
        print(f"\n===== ARM {name} (frozen_era5={frozen}) =====")
        hp = {**base, "frozen_era5": frozen}
        imp = impute(
            gappy,
            era5,
            aws_variables=aws,
            era5_variables=P["era5_variables"],
            twin=P["twin"],
            hparams=hp,
        )
        imp.to_csv(out / f"imputed_{name}.csv", index=False)
        rep[name] = metrics.evaluate(imp, truth, gappy, aws, seg)
        (out / f"metrics_{name}.json").write_text(json.dumps(rep[name], indent=2))

    _write_comparison(rep, aws, out, base)


def _write_comparison(rep, aws, out, hp) -> None:
    cats = ["overall"] + metrics.GAP_CATEGORIES
    lines: list[str] = []

    def emit(s=""):
        print(s)
        lines.append(s)

    emit(
        f"Contamination test | full vs frozen-ERA5 (L={hp.get('num_layers')}, "
        f"{hp.get('epochs')}ep, seed {hp.get('seed')})"
    )
    emit(
        "delta = full - frozen; NEG => full better (AWS->ERA5 helps, no contamination);"
    )
    emit("        POS => frozen better (AWS->ERA5 contaminates).\n")
    for v in aws:
        rng = rep["full"][v]["range"]
        emit(f"{v}  (range={rng:.2f})")
        emit(f"  {'category':22s} {'full':>9s} {'frozen':>9s} {'delta':>9s} {'%':>8s}")
        for c in cats:
            ef = rep["full"][v] if c == "overall" else rep["full"][v]["by_category"][c]
            ez = (
                rep["frozen"][v]
                if c == "overall"
                else rep["frozen"][v]["by_category"][c]
            )
            if ef is None or ez is None:
                continue
            d = ef["rmse"] - ez["rmse"]
            pct = 100.0 * d / ez["rmse"] if ez["rmse"] else 0.0
            tag = "full better" if d < 0 else "frozen better"
            emit(
                f"  {c:22s} {ef['rmse']:9.3f} {ez['rmse']:9.3f} "
                f"{d:+9.3f} {pct:+7.1f}% {tag}"
            )
        emit()
    (out / "COMPARISON.txt").write_text("\n".join(lines))
    print(f"wrote: {out / 'COMPARISON.txt'}")


if __name__ == "__main__":
    main()
