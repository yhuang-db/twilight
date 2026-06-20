"""Inject controlled, labeled missingness into a complete AWS truth series.

Takes a gap-free PROMICE truth slice and masks NaNs in metric-aligned regimes so
a downstream experiment can score imputation accuracy per regime. The metric
rule (see ``evaluation.metrics``) is: co-missing := all AWS vars NaN at t; long
:= per-variable consecutive-missing run > 72 h. The four resulting categories:

    random               short (<=72h), single variable
    long-gap-only        long  (> 72h), single variable
    co-missing-only      short (<=72h), all variables together
    long-gap-co-missing  long  (> 72h), all variables together  <- hard case

Segments are placed at random, non-overlapping (buffered) positions, so
single-variable gaps never coincide in time (never accidentally co-missing) and
the metric rule recovers exactly the intended category. Config-driven and
reproducible (seeded). A segment's category is recorded in the manifest.

Two config styles:
  * SHARE mode (preferred — TEST/VAL masking policy): ``target_fraction`` of all
    observed cells to mask, split by per-category ``[shares]`` (by cell count),
    with a ``[lengths]`` range per category. Events of each category are placed
    until that category's cell budget is filled.
  * REGIME mode (legacy): one or more ``[[regime]]`` blocks of fixed event count.

Configuration via TOML:

    truth           : str   complete AWS CSV (time + variables, no missing)
    output_gappy    : str   gappy CSV to write (truth with NaNs injected)
    output_segments : str   manifest CSV of every injected segment
    time_column     : str   optional, default "time"
    aws_variables   : list  optional; default = all non-time columns
    seed            : int   optional, default 0
    buffer_h        : int   optional, min hours between injected segments (12)

    [[regime]]
    mode     : str              "co" (mask all aws_variables together) or
                                "each" (n segments per variable, single-var)
    n        : int              segments per regime ("co") or per variable ("each")
    length_h : int | [lo, hi]   fixed length, or uniform-random hours in [lo, hi]

Paths resolve against the CWD (repo root) when relative.

Run:
    uv run python data_process/inject_gaps/inject_gaps.py path/to/config.toml
"""

from __future__ import annotations

import argparse
import sys
import tomllib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SHORT_GAP_MAX = 72  # keep in sync with evaluation.metrics.SHORT_GAP_MAX
_PLACE_ATTEMPTS = 100_000

# The four missing-pattern categories (order = evaluation.metrics.GAP_CATEGORIES)
# and whether each masks all variables (co) or one variable (each), short or long.
CATEGORIES = ["random", "long-gap-only", "co-missing-only", "long-gap-co-missing"]
_CAT_IS_CO = {
    "random": False,
    "long-gap-only": False,
    "co-missing-only": True,
    "long-gap-co-missing": True,
}
_CAT_IS_LONG = {
    "random": False,
    "long-gap-only": True,
    "co-missing-only": False,
    "long-gap-co-missing": True,
}


def _resolve(path_str: str) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (Path.cwd() / p).resolve()


def load_config(toml_path: Path) -> dict[str, Any]:
    with toml_path.open("rb") as f:
        cfg = tomllib.load(f)

    for key in ("truth", "output_gappy", "output_segments"):
        if key not in cfg:
            raise ValueError(f"{toml_path}: missing required key '{key}'")

    cfg.setdefault("time_column", "time")
    cfg.setdefault("seed", 0)
    cfg.setdefault("buffer_h", 12)

    # Two config styles: cell-share/budget mode (preferred) or legacy [[regime]].
    if "shares" in cfg or "target_fraction" in cfg:
        _validate_share_config(toml_path, cfg)
    else:
        _validate_regime_config(toml_path, cfg)
    return cfg


def _validate_regime_config(toml_path: Path, cfg: dict[str, Any]) -> None:
    regimes = cfg.get("regime")
    if not isinstance(regimes, list) or not regimes:
        raise ValueError(f"{toml_path}: expected one or more '[[regime]]' tables")
    for i, r in enumerate(regimes):
        if r.get("mode") not in ("co", "each"):
            raise ValueError(f"{toml_path}: regime[{i}].mode must be 'co' or 'each'")
        if not isinstance(r.get("n"), int) or r["n"] < 1:
            raise ValueError(f"{toml_path}: regime[{i}].n must be a positive int")
        length = r.get("length_h")
        ok_int = isinstance(length, int) and length >= 1
        ok_range = (
            isinstance(length, list)
            and len(length) == 2
            and all(isinstance(x, int) for x in length)
            and 1 <= length[0] <= length[1]
        )
        if not (ok_int or ok_range):
            raise ValueError(
                f"{toml_path}: regime[{i}].length_h must be an int or [lo, hi]"
            )


def _validate_share_config(toml_path: Path, cfg: dict[str, Any]) -> None:
    tf = cfg.get("target_fraction")
    if not isinstance(tf, (int, float)) or not (0 < tf < 1):
        raise ValueError(f"{toml_path}: target_fraction must be in (0, 1)")
    shares, lengths = cfg.get("shares"), cfg.get("lengths")
    if not isinstance(shares, dict) or not isinstance(lengths, dict):
        raise ValueError(f"{toml_path}: share mode needs [shares] and [lengths] tables")
    for cat in CATEGORIES:
        if cat not in shares or cat not in lengths:
            raise ValueError(f"{toml_path}: [shares] and [lengths] must define '{cat}'")
        spec = lengths[cat]
        lo, hi = (spec[0], spec[1]) if isinstance(spec, list) else (spec, spec)
        if not (isinstance(lo, int) and isinstance(hi, int) and 1 <= lo <= hi):
            raise ValueError(f"{toml_path}: lengths.{cat} must be int or [lo, hi]")
        if _CAT_IS_LONG[cat] and lo <= SHORT_GAP_MAX:
            raise ValueError(
                f"{toml_path}: '{cat}' is long; lengths.{cat} lo must be > {SHORT_GAP_MAX}"
            )
        if not _CAT_IS_LONG[cat] and hi > SHORT_GAP_MAX:
            raise ValueError(
                f"{toml_path}: '{cat}' is short; lengths.{cat} hi must be <= {SHORT_GAP_MAX}"
            )
    s = sum(float(shares[c]) for c in CATEGORIES)
    if abs(s - 1.0) > 1e-6:
        raise ValueError(f"{toml_path}: [shares] must sum to 1 (got {s:.4f})")


def _category(mode: str, length: int) -> str:
    co, long = mode == "co", length > SHORT_GAP_MAX
    if co:
        return "long-gap-co-missing" if long else "co-missing-only"
    return "long-gap-only" if long else "random"


def _sample_length(rng: np.random.Generator, spec: int | list[int]) -> int:
    if isinstance(spec, list):
        return int(rng.integers(spec[0], spec[1] + 1))
    return int(spec)


def _place(
    rng: np.random.Generator, occupied: np.ndarray, length: int, buffer: int
) -> int | None:
    """Random start whose [start-buffer, start+length+buffer] span is free; mark it."""
    n = len(occupied)
    if length > n:
        return None
    for _ in range(_PLACE_ATTEMPTS):
        start = int(rng.integers(0, n - length + 1))
        lo, hi = max(0, start - buffer), min(n, start + length + buffer)
        if not occupied[lo:hi].any():
            occupied[start : start + length] = True
            return start
    return None


def inject(
    truth: pd.DataFrame, aws_variables: list[str], time_col: str, cfg: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    n = len(truth)
    time = truth[time_col].to_numpy()
    col_idx = {v: truth.columns.get_loc(v) for v in aws_variables}
    rng = np.random.default_rng(int(cfg["seed"]))
    buffer = int(cfg["buffer_h"])

    gappy = truth.copy()
    occupied = np.zeros(n, dtype=bool)
    segments: list[dict] = []
    skipped = 0

    for r in cfg["regime"]:
        mode = r["mode"]
        # ("co", all vars) once per n; ("each", one var) n times per variable.
        placements = (
            [aws_variables] * r["n"]
            if mode == "co"
            else [[v] for v in aws_variables for _ in range(r["n"])]
        )
        for variables in placements:
            length = _sample_length(rng, r["length_h"])
            start = _place(rng, occupied, length, buffer)
            if start is None:
                skipped += 1
                continue
            for v in variables:
                gappy.iloc[start : start + length, col_idx[v]] = np.nan
            segments.append(
                {
                    "category": _category(mode, length),
                    "variables": "+".join(variables),
                    "start_time": time[start],
                    "end_time": time[start + length - 1],
                    "length_h": length,
                }
            )

    if skipped:
        print(
            f"  WARN  could not place {skipped} segment(s) (series too full)",
            file=sys.stderr,
        )

    manifest = (
        pd.DataFrame(segments).sort_values("start_time").reset_index(drop=True)
        if segments
        else pd.DataFrame(
            columns=["category", "variables", "start_time", "end_time", "length_h"]
        )
    )
    return gappy, manifest


def inject_by_share(
    truth: pd.DataFrame, aws_variables: list[str], time_col: str, cfg: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cell-share mode: mask ``target_fraction`` of all observed cells, split by
    per-category cell ``[shares]``. For each category, place events (co = all
    variables, each = one random variable) of the configured length until that
    category's cell budget is filled. The final event of a category may overshoot
    its budget slightly; the printed report shows the achieved shares."""
    n = len(truth)
    D = len(aws_variables)
    time = truth[time_col].to_numpy()
    col_idx = {v: truth.columns.get_loc(v) for v in aws_variables}
    rng = np.random.default_rng(int(cfg["seed"]))
    buffer = int(cfg["buffer_h"])

    budget = float(cfg["target_fraction"]) * (n * D)  # total cells to mask
    shares, lengths = cfg["shares"], cfg["lengths"]
    # Co categories mask all vars by default; `co_variables` restricts them to a
    # subset (e.g. ["dlhf_u","dshf_u"] -> the flux pair co-misses while radiation
    # stays observed). The manifest records the subset so label-driven scoring
    # (evaluation.metrics) attributes the category to exactly those variables.
    co_vars = list(cfg.get("co_variables") or aws_variables)
    # `co_subset_size` = [lo, hi] makes the SHORT co category (`co-missing-only`)
    # mask a random size-in-[lo,hi] subset of all aws_variables per event (the
    # guaranteed long block still uses `co_variables`). Lets total missingness
    # exceed |co_variables|/D: e.g. a fixed 2-var long flux gap plus scattered
    # 2-4 var co-missing pushes the cap from 2/6 up toward 4/6.
    co_subset = cfg.get("co_subset_size")

    gappy = truth.copy()
    occupied = np.zeros(n, dtype=bool)
    segments: list[dict] = []

    # Large contiguous blocks (esp. a long co-missing gap) must be placed before
    # short gaps fill the series, or no free span remains. `place_long_first`
    # opts into longest-first ordering; default keeps the legacy category order.
    order = (
        ["long-gap-co-missing", "long-gap-only", "co-missing-only", "random"]
        if cfg.get("place_long_first")
        else CATEGORIES
    )
    for cat in order:
        cat_budget = float(shares[cat]) * budget
        masked, fails = 0, 0
        while masked < cat_budget:
            length = _sample_length(rng, lengths[cat])
            if not _CAT_IS_CO[cat]:
                variables = [aws_variables[int(rng.integers(D))]]
            elif co_subset is not None and cat == "co-missing-only":
                k = int(rng.integers(co_subset[0], co_subset[1] + 1))
                variables = list(rng.choice(aws_variables, size=k, replace=False))
            else:
                variables = co_vars
            start = _place(rng, occupied, length, buffer)
            if start is None:
                fails += 1
                if fails >= 200:
                    break  # series too full to place more
                continue
            for v in variables:
                gappy.iloc[start : start + length, col_idx[v]] = np.nan
            masked += length * len(variables)
            # When a long co-missing block masks only a subset (`co_variables`),
            # `co_overlappable` frees its rows so gaps on the OTHER variables may
            # coincide in time -- modelling that during a long outage of one
            # sensor group the others can also drop. Without it the subset block
            # would reserve its whole span and cap total missingness at
            # |co_variables|/D.
            if cat == "long-gap-co-missing" and cfg.get("co_overlappable"):
                occupied[start : start + length] = False
            segments.append(
                {
                    "category": cat,
                    "variables": "+".join(variables),
                    "start_time": time[start],
                    "end_time": time[start + length - 1],
                    "length_h": length,
                }
            )
        if masked < cat_budget:
            print(
                f"  WARN  category '{cat}' under-filled: "
                f"{int(masked)}/{int(cat_budget)} cells (series too full)",
                file=sys.stderr,
            )

    manifest = (
        pd.DataFrame(segments).sort_values("start_time").reset_index(drop=True)
        if segments
        else pd.DataFrame(
            columns=["category", "variables", "start_time", "end_time", "length_h"]
        )
    )
    return gappy, manifest


def _run_lengths(missing: np.ndarray) -> np.ndarray:
    out = np.zeros(len(missing), dtype=np.int64)
    i, n = 0, len(missing)
    while i < n:
        if missing[i]:
            j = i
            while j < n and missing[j]:
                j += 1
            out[i:j] = j - i
            i = j
        else:
            i += 1
    return out


def report(gappy: pd.DataFrame, aws_variables: list[str]) -> None:
    """Reclassify masked cells with the metric rule, as a check the regimes
    were recovered cleanly."""
    n = len(gappy)
    co = gappy[aws_variables].isna().all(axis=1).to_numpy()
    cats = ["random", "long-gap-only", "co-missing-only", "long-gap-co-missing"]
    print(f"\nmasked-cell counts by metric-rule category (of {n} timesteps):")
    print(f"  {'variable':8s}" + "".join(f"{c:>22s}" for c in cats) + f"{'total':>9s}")
    for v in aws_variables:
        miss = gappy[v].isna().to_numpy()
        long = _run_lengths(miss) > SHORT_GAP_MAX
        sel = {
            "random": miss & ~co & ~long,
            "long-gap-only": miss & ~co & long,
            "co-missing-only": miss & co & ~long,
            "long-gap-co-missing": miss & co & long,
        }
        row = "".join(f"{int(sel[c].sum()):>22d}" for c in cats)
        print(f"  {v:8s}{row}{int(miss.sum()):>9d}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path, help="Path to TOML configuration file.")
    args = parser.parse_args(argv)

    if not args.config.exists():
        print(f"Config not found: {args.config}", file=sys.stderr)
        return 1

    cfg = load_config(args.config)
    time_col = cfg["time_column"]
    truth = pd.read_csv(_resolve(cfg["truth"]), parse_dates=[time_col])
    aws_variables = cfg.get("aws_variables") or [
        c for c in truth.columns if c != time_col
    ]

    if truth[aws_variables].isna().any().any():
        print("truth must be complete (no missing in aws_variables)", file=sys.stderr)
        return 2

    print(f"Injecting gaps into {len(truth)} rows, variables {aws_variables}")
    if "shares" in cfg or "target_fraction" in cfg:
        gappy, manifest = inject_by_share(truth, aws_variables, time_col, cfg)
    else:
        gappy, manifest = inject(truth, aws_variables, time_col, cfg)

    out_gappy, out_seg = _resolve(cfg["output_gappy"]), _resolve(cfg["output_segments"])
    for p in (out_gappy, out_seg):
        p.parent.mkdir(parents=True, exist_ok=True)
    gappy.to_csv(out_gappy, index=False)
    manifest.to_csv(out_seg, index=False)

    report(gappy, aws_variables)
    print(f"\nwrote: {out_gappy}")
    print(f"       {out_seg}  ({len(manifest)} segments)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
