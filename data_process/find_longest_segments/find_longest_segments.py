"""Find the top-K longest continuous time-series segments across CSV files.

A "continuous segment" is a maximal run of rows where:
    1. consecutive timestamps differ by exactly the file's inferred (or
       configured) sampling step, and
    2. every variable in a (concrete) combo is non-missing.

This script finds segments for **one or more variable combos** in a single
run, and supports **alias groups** so a combo slot can be satisfied by any one
of several candidate columns -- held fixed across the whole segment (no
mid-segment splicing between candidates).

Configuration (TOML)
--------------------
    directories  : list[str]   one or more directories to scan
    top_k        : int         segments to keep per combo (default 10)
    glob         : str         file glob (default "*.csv")
    time_column  : str         timestamp column name (default "time")
    step         : str         optional pandas step, e.g. "1h" (else inferred
                               per file as the modal positive diff)
    output_dir   : str         where to write result CSVs
                               (default: the TOML's parent directory)

    [groups]                   optional alias -> candidate columns
    wspd = ["wspd_u", "wspd_l"]
    t    = ["t_u", "t_l"]

    [[combos]]                 one block per combo (repeatable)
    variables = ["t_u", "ulr"]

    [[combos]]
    name      = "thermo_wind"  # optional output label (else tokens joined by _)
    variables = ["t", "wspd"]  # tokens may be raw columns or alias names

    [[combos]]
    variables = ["t", "p", "wspd", "wdir"]
    minimum   = 3              # search any subset of >=3 of these (see below)
    # exact   = true           # ... or restrict to exactly-3 subsets

Legacy single-combo form (top-level ``variables = [...]``) still works.

Alias semantics
---------------
A combo's tokens are expanded over the Cartesian product of their candidates
(a raw column is its own sole candidate). Each concrete expansion is searched
independently; a segment is always valid under one fixed expansion, so the
candidates of an alias are never spliced together within a segment. For a
combo, the reported top-K is taken over the union of its expansions' segments
(exact-duplicate time ranges removed); the winning expansion is recorded in the
``resolved_variables`` column.

Minimum (subset) combos
-----------------------
If a combo sets ``minimum = k``, it is searched over **every subset of ``k`` or
more of its variables**; add ``exact = true`` to search **only size-``k``
subsets**. Each subset is still alias-expanded and held fixed across a segment.
The reported top-K is the union over all searched subsets; ``resolved_variables``
shows which concrete columns produced each segment. The default output name
becomes ``<tokens>_min<k>`` (or ``<tokens>_eq<k>`` when exact). Omit ``minimum``
to require *all* listed variables (the default).

Because requiring fewer columns can only lengthen a run, larger subsets yield
shorter segments that rarely enter the top-K, so ``exact = true`` usually gives
essentially the same longest segments as ``>= k`` while searching far fewer
combinations. The count grows combinatorially (subsets x alias choices); a
progress bar reports it, and very large non-exact searches over many variables
can be infeasible -- prefer ``exact`` or fewer variables.

Output: one CSV per combo named ``<combo>_top<k>.csv`` with columns
``directory, file_name, start_time, end_time, timesteps, resolved_variables``.

Run:
    uv run python data_process/find_longest_segments/find_longest_segments.py path/to/config.toml
"""

from __future__ import annotations

import argparse
import itertools
import sys
import tomllib
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm


@dataclass(frozen=True)
class Segment:
    directory: str
    file_name: str
    start_time: pd.Timestamp
    end_time: pd.Timestamp
    timesteps: int
    resolved_variables: str


@dataclass(frozen=True)
class Combo:
    name: str  # output label
    tokens: tuple[str, ...]  # logical tokens as written (alias names or columns)
    minimum: int | None  # None => strict (all tokens); else subset search
    exact: bool  # minimum only: True => exactly `minimum` tokens, not >=
    materialized: tuple[tuple[str, ...], ...] | None  # strict combos: all expansions
    n_expansions: int  # total column-combinations to search (progress total)


def _dedupe(seq: list[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    out: list[str] = []
    for x in seq:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return tuple(out)


def expand_combo(
    tokens: list[str], groups: dict[str, list[str]]
) -> tuple[tuple[str, ...], ...]:
    """Cartesian product over each token's candidates (raw column -> [column])."""
    choices = [groups.get(tok, [tok]) for tok in tokens]
    expansions: list[tuple[str, ...]] = []
    seen: set[frozenset[str]] = set()
    for combo in itertools.product(*choices):
        cols = _dedupe(list(combo))
        key = frozenset(cols)
        if key not in seen:
            seen.add(key)
            expansions.append(cols)
    return tuple(expansions)


def gen_min_expansions(
    tokens: tuple[str, ...], groups: dict[str, list[str]], minimum: int, exact: bool
) -> Iterator[tuple[str, ...]]:
    """Lazily yield column-combinations for subsets of `minimum` tokens.

    ``exact`` -> only size-``minimum`` subsets; otherwise every subset of size
    ``minimum``..len(tokens). Each subset is alias-expanded. Generation is lazy
    (no materialization) so huge non-exact searches don't exhaust memory.
    Duplicate column-sets from different subsets (possible only when aliases
    share candidates) are not deduped here -- identical output time ranges are
    removed downstream.
    """
    sizes = (minimum,) if exact else range(minimum, len(tokens) + 1)
    for r in sizes:
        for subset in itertools.combinations(tokens, r):
            yield from expand_combo(list(subset), groups)


def count_min_expansions(
    tokens: list[str], groups: dict[str, list[str]], minimum: int, exact: bool
) -> int:
    """Number of column-combinations ``gen_min_expansions`` will yield.

    Computed combinatorially (no enumeration): each subset contributes the size
    of its alias Cartesian product, so the total is a sum of weighted elementary
    symmetric terms ``e_r`` of the per-token candidate counts. Exact when aliases
    are disjoint (the norm); a slight over-estimate if a subset's tokens share
    candidate columns.
    """
    counts = [len(groups.get(t, [t])) for t in tokens]
    n = len(counts)
    e = [1] + [0] * n  # e[r] = sum over r-subsets of products of candidate counts
    for c in counts:
        for r in range(n, 0, -1):
            e[r] += e[r - 1] * c
    return e[minimum] if exact else sum(e[minimum:])


def combo_expansions(
    combo: Combo, groups: dict[str, list[str]]
) -> Iterable[tuple[str, ...]]:
    """The column-combinations to search for a combo (tuple or lazy generator)."""
    if combo.materialized is not None:
        return combo.materialized
    assert combo.minimum is not None
    return gen_min_expansions(combo.tokens, groups, combo.minimum, combo.exact)


def _top_k_dedup(segments: list[Segment], top_k: int) -> list[Segment]:
    """Sort by length desc, drop exact-duplicate time ranges, keep the top ``k``."""
    segments.sort(key=lambda s: s.timesteps, reverse=True)
    seen: set[tuple[str, str, pd.Timestamp, pd.Timestamp]] = set()
    top: list[Segment] = []
    for s in segments:  # same span can be reached via >1 candidate/subset
        key = (s.directory, s.file_name, s.start_time, s.end_time)
        if key in seen:
            continue
        seen.add(key)
        top.append(s)
        if len(top) >= top_k:
            break
    return top


def load_config(toml_path: Path) -> dict[str, Any]:
    with toml_path.open("rb") as f:
        cfg = tomllib.load(f)

    dirs = cfg.get("directories")
    if not isinstance(dirs, list) or not dirs:
        raise ValueError(
            f"{toml_path}: 'directories' must be a non-empty list of paths"
        )

    groups = cfg.get("groups", {})
    if not isinstance(groups, dict) or any(
        not isinstance(v, list) or not v for v in groups.values()
    ):
        raise ValueError(f"{toml_path}: '[groups]' values must be non-empty lists")

    raw_combos: list[dict[str, Any]] = []
    if "combos" in cfg:
        if not isinstance(cfg["combos"], list) or not cfg["combos"]:
            raise ValueError(
                f"{toml_path}: '[[combos]]' must be a non-empty array of tables"
            )
        raw_combos = cfg["combos"]
    elif "variables" in cfg:  # legacy single-combo form
        block = {"variables": cfg["variables"]}
        if "minimum" in cfg:
            block["minimum"] = cfg["minimum"]
        raw_combos = [block]
    else:
        raise ValueError(
            f"{toml_path}: provide '[[combos]]' blocks or a top-level 'variables'"
        )

    combos: list[Combo] = []
    for block in raw_combos:
        tokens = block.get("variables")
        if not isinstance(tokens, list) or not tokens:
            raise ValueError(
                f"{toml_path}: each combo needs a non-empty 'variables' list"
            )
        minimum = block.get("minimum")
        exact = block.get("exact", False)
        if not isinstance(exact, bool):
            raise ValueError(f"{toml_path}: combo 'exact' must be true or false")
        if minimum is None:
            if exact:
                raise ValueError(f"{toml_path}: combo 'exact' requires 'minimum'")
            materialized = expand_combo(tokens, groups)
            combos.append(
                Combo(
                    name=block.get("name") or "_".join(tokens),
                    tokens=tuple(tokens),
                    minimum=None,
                    exact=False,
                    materialized=materialized,
                    n_expansions=len(materialized),
                )
            )
        else:
            if (
                not isinstance(minimum, int)
                or isinstance(minimum, bool)
                or not (1 <= minimum <= len(tokens))
            ):
                raise ValueError(
                    f"{toml_path}: combo 'minimum' must be an int in "
                    f"[1, {len(tokens)}] (got {minimum!r})"
                )
            suffix = f"_eq{minimum}" if exact else f"_min{minimum}"
            combos.append(
                Combo(
                    name=block.get("name") or f"{'_'.join(tokens)}{suffix}",
                    tokens=tuple(tokens),
                    minimum=minimum,
                    exact=exact,
                    materialized=None,
                    n_expansions=count_min_expansions(tokens, groups, minimum, exact),
                )
            )

    cfg["_combos"] = combos
    cfg["_groups"] = groups
    cfg.setdefault("top_k", 10)
    cfg.setdefault("glob", "*.csv")
    cfg.setdefault("time_column", "time")
    return cfg


def load_frames(
    cfg: dict[str, Any], needed: set[str]
) -> dict[Path, tuple[pd.DataFrame, pd.Timedelta | None]]:
    """Read each matched file once (time + needed cols) and pin its step."""
    time_col: str = cfg["time_column"]
    glob: str = cfg["glob"]
    fixed_step = pd.Timedelta(cfg["step"]) if "step" in cfg else None

    files: list[Path] = []
    for d in cfg["directories"]:
        p = Path(d)
        if not p.is_dir():
            print(f"  WARN  not a directory: {p}", file=sys.stderr)
            continue
        files.extend(sorted(p.glob(glob)))

    if not files:
        print("No files matched.", file=sys.stderr)
        return {}

    cache: dict[Path, tuple[pd.DataFrame, pd.Timedelta | None]] = {}
    for f in files:
        try:
            df = pd.read_csv(f, usecols=lambda c: c == time_col or c in needed)
        except Exception as e:
            print(f"  ERR  {f.name}: {e}", file=sys.stderr)
            continue
        if time_col not in df.columns:
            continue
        df[time_col] = pd.to_datetime(df[time_col], errors="coerce", utc=False)
        df = df.dropna(subset=[time_col]).sort_values(time_col).reset_index(drop=True)
        if df.empty:
            continue

        step = fixed_step
        if step is None:
            diffs = df[time_col].diff().dropna()
            diffs = diffs[diffs > pd.Timedelta(0)]
            step = diffs.mode().iloc[0] if not diffs.empty else None
        cache[f] = (df, step)

    print(f"Scanning {len(cache)} file(s) for {len(cfg['_combos'])} combo(s) ...")
    return cache


def segments_for(
    df: pd.DataFrame,
    step: pd.Timedelta | None,
    path: Path,
    variables: tuple[str, ...],
    time_col: str,
) -> list[Segment]:
    if step is None or any(v not in df.columns for v in variables):
        return []

    valid = df[list(variables)].notna().all(axis=1).to_numpy()
    if not valid.any():
        return []

    n = len(df)
    times = df[time_col].to_numpy()
    gap_ok = np.empty(n, dtype=bool)
    gap_ok[0] = True
    if n > 1:
        gap_ok[1:] = (times[1:] - times[:-1]) == np.timedelta64(step)

    prev_valid = np.empty(n, dtype=bool)
    prev_valid[0] = False
    if n > 1:
        prev_valid[1:] = valid[:-1]

    is_start = valid & ~(gap_ok & prev_valid)
    seg_id = np.where(valid, is_start.cumsum(), -1)

    sub = pd.DataFrame({"_seg": seg_id, time_col: df[time_col]})
    grouped = (
        sub[sub["_seg"] != -1]
        .groupby("_seg", sort=False)[time_col]
        .agg(["min", "max", "size"])
    )

    resolved = ",".join(variables)
    return [
        Segment(
            directory=str(path.parent),
            file_name=path.name,
            start_time=row["min"],
            end_time=row["max"],
            timesteps=int(row["size"]),
            resolved_variables=resolved,
        )
        for _, row in grouped.iterrows()
    ]


def top_k_for_combo(
    combo: Combo,
    cache: dict[Path, tuple[pd.DataFrame, pd.Timedelta | None]],
    time_col: str,
    top_k: int,
    groups: dict[str, list[str]],
) -> list[Segment]:
    expansions: Iterable[tuple[str, ...]] = combo_expansions(combo, groups)
    if combo.n_expansions > 1:  # progress bar over column-combinations
        expansions = tqdm(
            expansions,
            total=combo.n_expansions,
            desc=combo.name,
            unit="combo",
            leave=False,
        )

    kept: list[Segment] = []
    buf: list[Segment] = []  # trim periodically so memory stays bounded
    for expansion in expansions:
        for path, (df, step) in cache.items():
            buf.extend(segments_for(df, step, path, expansion, time_col))
        if len(buf) >= 20000:
            kept = _top_k_dedup(kept + buf, top_k)
            buf = []
    return _top_k_dedup(kept + buf, top_k)


def write_combo_csv(
    name: str, segments: list[Segment], out_dir: Path, top_k: int
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{name}_top{top_k}.csv"
    pd.DataFrame(
        [
            {
                "directory": s.directory,
                "file_name": s.file_name,
                "start_time": s.start_time,
                "end_time": s.end_time,
                "timesteps": s.timesteps,
                "resolved_variables": s.resolved_variables,
            }
            for s in segments
        ],
        columns=[
            "directory",
            "file_name",
            "start_time",
            "end_time",
            "timesteps",
            "resolved_variables",
        ],
    ).to_csv(out_path, index=False)
    return out_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path, help="Path to TOML configuration file.")
    args = parser.parse_args(argv)

    if not args.config.exists():
        print(f"Config not found: {args.config}", file=sys.stderr)
        return 1

    cfg = load_config(args.config)
    combos: list[Combo] = cfg["_combos"]
    groups: dict[str, list[str]] = cfg["_groups"]
    top_k = int(cfg["top_k"])
    time_col: str = cfg["time_column"]

    needed: set[str] = set()
    for combo in combos:
        if combo.materialized is not None:
            needed.update(c for exp in combo.materialized for c in exp)
        else:  # every token appears in some searched subset -> all candidates
            needed.update(c for tok in combo.tokens for c in groups.get(tok, [tok]))
    cache = load_frames(cfg, needed)
    if not cache:
        print("No usable files.", file=sys.stderr)
        return 2

    out_dir = (
        Path(cfg["output_dir"]) if "output_dir" in cfg else args.config.resolve().parent
    )

    summary: list[tuple[str, Segment | None]] = []
    for combo in combos:
        if combo.n_expansions > 1_000_000:
            print(
                f"  WARN  combo '{combo.name}': {combo.n_expansions:,} combinations "
                f"-- may be infeasible; consider 'exact = true' or fewer variables",
                file=sys.stderr,
            )
        top = top_k_for_combo(combo, cache, time_col, top_k, groups)
        if not top:
            print(f"  WARN  combo '{combo.name}': no segments found", file=sys.stderr)
            summary.append((combo.name, None))
            continue
        out_path = write_combo_csv(combo.name, top, out_dir, top_k)
        print(f"  {combo.name}: top {len(top)} -> {out_path}")
        summary.append((combo.name, top[0]))

    width = max((len(n) for n, _ in summary), default=5)
    print(f"\n{'combo':{width}s}  {'best_len':>8s}  {'station':22s}  resolved")
    print("-" * (width + 2 + 8 + 2 + 22 + 2 + 20))
    for name, best in summary:
        if best is None:
            print(f"{name:{width}s}  {'-':>8s}")
            continue
        print(
            f"{name:{width}s}  {best.timesteps:8d}  {best.file_name:22s}  {best.resolved_variables}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
