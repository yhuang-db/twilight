"""Extract a time-series slice (selected variables, time range) from a CSV file.

Configuration via TOML — one or more ``[[extract]]`` entries with:

    file        : str         path to the source CSV
    variables   : list[str]   columns to keep alongside the time column
    start       : str         start timestamp (inclusive), pandas-parseable
    end         : str         end timestamp (inclusive), pandas-parseable
    time_column : str         optional, default "time"
    output      : str         optional explicit output path

Path resolution: relative paths in ``file`` and ``output`` are tried first
against the current working directory; if not found, against the TOML's
parent directory. Default output (when ``output`` is omitted) is written next
to the TOML as ``<source-stem>__<start>__<end>.csv`` with timestamps in
``YYYYMMDDTHHMMSS`` form.

Run:
    uv run python data_process/extract_aws/extract_aws.py path/to/config.toml
"""

from __future__ import annotations

import argparse
import sys
import tomllib
from pathlib import Path
from typing import Any

import pandas as pd


def _ts_filename(ts: pd.Timestamp) -> str:
    return ts.strftime("%Y%m%dT%H%M%S")


def _resolve_input(path_str: str, base_dir: Path) -> Path:
    p = Path(path_str)
    if p.is_absolute():
        return p
    if p.exists():
        return p.resolve()
    return (base_dir / p).resolve()


def _resolve_output(path_str: str, base_dir: Path) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (base_dir / p).resolve()


def load_extracts(toml_path: Path) -> list[dict[str, Any]]:
    with toml_path.open("rb") as f:
        cfg = tomllib.load(f)

    items = cfg.get("extract")
    if not isinstance(items, list) or not items:
        raise ValueError(
            f"{toml_path}: expected one or more '[[extract]]' tables-of-arrays."
        )

    for i, e in enumerate(items):
        for key in ("file", "variables", "start", "end"):
            if key not in e:
                raise ValueError(
                    f"{toml_path}: extract[{i}] missing required key '{key}'"
                )
        if not isinstance(e["variables"], list) or not e["variables"]:
            raise ValueError(
                f"{toml_path}: extract[{i}].variables must be a non-empty list"
            )
    return items


def extract_slice(
    source: Path,
    variables: list[str],
    start: pd.Timestamp | str,
    end: pd.Timestamp | str,
    time_column: str = "time",
) -> pd.DataFrame:
    """Read ``source`` CSV and return rows with ``time_column`` in ``[start, end]``.

    The returned DataFrame contains only ``[time_column, *variables]``, sorted
    by time with index reset. Reusable from other scripts (e.g. align_era5).
    """
    src = Path(source)
    if not src.exists():
        raise FileNotFoundError(src)

    start_ts = pd.to_datetime(start)
    end_ts = pd.to_datetime(end)
    if start_ts > end_ts:
        raise ValueError(f"start ({start_ts}) is after end ({end_ts})")

    keep = {time_column, *variables}
    df = pd.read_csv(src, usecols=lambda c: c in keep)

    missing = [v for v in (time_column, *variables) if v not in df.columns]
    if missing:
        raise ValueError(f"{src.name}: missing columns {missing}")

    df[time_column] = pd.to_datetime(df[time_column], errors="coerce")
    df = df.dropna(subset=[time_column]).sort_values(time_column)
    mask = (df[time_column] >= start_ts) & (df[time_column] <= end_ts)
    return df.loc[mask, [time_column, *variables]].reset_index(drop=True)


def run_one(item: dict[str, Any], base_dir: Path) -> tuple[Path, int]:
    src = _resolve_input(item["file"], base_dir)
    time_col = item.get("time_column", "time")
    start = pd.to_datetime(item["start"])
    end = pd.to_datetime(item["end"])
    df = extract_slice(src, list(item["variables"]), start, end, time_col)

    if "output" in item:
        out = _resolve_output(item["output"], base_dir)
    else:
        name = f"{src.stem}__{_ts_filename(start)}__{_ts_filename(end)}.csv"
        out = base_dir / name
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return out, len(df)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path, help="Path to TOML configuration file.")
    args = parser.parse_args(argv)

    if not args.config.exists():
        print(f"Config not found: {args.config}", file=sys.stderr)
        return 1

    items = load_extracts(args.config)
    base_dir = args.config.resolve().parent

    print(f"Running {len(items)} extract(s) from {args.config}")
    failed = 0
    for i, item in enumerate(items, 1):
        print(
            f"\n[{i}/{len(items)}] {item['file']}  [{item['start']} .. {item['end']}]"
        )
        try:
            out, n = run_one(item, base_dir)
            note = "" if n else "  (warning: 0 rows in range)"
            print(f"   wrote {n} rows -> {out}{note}")
        except Exception as e:
            failed += 1
            print(f"   FAILED: {e}", file=sys.stderr)

    print(f"\nDone: {len(items) - failed} ok, {failed} failed.")
    return 0 if failed == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
