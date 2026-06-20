"""Precompute converted ERA5 point series at PROMICE station locations.

For each (station, ERA5 variable) this samples the ERA5 *nearest grid cell* to
the station, applies the ERA5 -> AWS unit conversion, and writes a small
parquet ``<var>_<station>.parquet`` (columns: ``time``, ``<var>``). The time
span is the station's AWS data range intersected with ERA5 coverage:

    start = max(earliest AWS, earliest ERA5)
    end   = min(latest AWS,   latest ERA5[, end_time])

so every row carries a real ERA5 value. The optional ``end_time`` caps the end
at a fixed timestamp -- handy to align every variable to a common cutoff even
though their ERA5 files end at slightly different times; it only ever truncates
(never extends past each variable's ERA5 coverage). This is a point-level cache
(one grid cell per station), not a converted grid -- see ``conversion_era5.md``
(sibling).

Configuration via TOML:

    promice_dir    : str         directory of "<station>_hour.csv" files
    kind           : str         "station" (l2) or "site" (l3)
    era5_dir       : str         directory of "<var>_*.grib" files
    era5_variables : list[str]   optional; default = all prefixes on disk
    stations       : list[str]   optional; default = all "*_hour.csv" found
    output_dir     : str         optional, default "data/era5_points"
    time_column    : str         optional, default "time"
    end_time       : str         optional; inclusive hard cap on the end
                                 timestamp. Omit for min(aws_end, era5_end).

Relative ``promice_dir`` / ``era5_dir`` are resolved first against the CWD,
then against the TOML's parent directory; ``output_dir`` is resolved against
the CWD (so "data/era5_points" lands at the repo root).

Run:
    uv run python data_process/etl_era5/etl_era5_point.py path/to/config.toml
"""

from __future__ import annotations

import argparse
import re
import sys
import tomllib
from pathlib import Path
from typing import Any

import pandas as pd

# Reuse the ERA5 location / sampling / conversion helpers from align_era5
# (same sys.path pattern align_era5 itself uses to import its siblings).
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from align_era5.align_era5 import (  # noqa: E402
    apply_unit_conversion,
    determine_location,
    open_era5_var,
    sample_nearest,
)


def _resolve_input(path_str: str, base_dir: Path) -> Path:
    p = Path(path_str)
    if p.is_absolute():
        return p
    if p.exists():
        return p.resolve()
    return (base_dir / p).resolve()


def _resolve_output_dir(path_str: str) -> Path:
    """Resolve a (data) output dir against the CWD, not the TOML's directory."""
    p = Path(path_str)
    return p if p.is_absolute() else (Path.cwd() / p).resolve()


def load_config(toml_path: Path) -> dict[str, Any]:
    with toml_path.open("rb") as f:
        cfg = tomllib.load(f)

    for key in ("promice_dir", "era5_dir", "kind"):
        if key not in cfg:
            raise ValueError(f"{toml_path}: missing required key '{key}'")

    kind = str(cfg["kind"]).lower()
    if kind not in ("station", "site"):
        raise ValueError(
            f"{toml_path}: 'kind' must be 'station' or 'site' (got '{cfg['kind']}')"
        )
    cfg["kind"] = kind

    for key in ("era5_variables", "stations"):
        if key in cfg and not isinstance(cfg[key], list):
            raise ValueError(f"{toml_path}: '{key}' must be a list")

    cfg.setdefault("output_dir", "data/era5_points")
    cfg.setdefault("time_column", "time")

    end_time = cfg.get("end_time")
    if end_time is not None:
        try:
            cfg["end_time"] = pd.Timestamp(end_time)
        except (ValueError, TypeError) as e:
            raise ValueError(f"{toml_path}: invalid 'end_time' ({end_time!r}): {e}")
    else:
        cfg["end_time"] = None
    return cfg


def discover_era5_vars(era5_dir: Path) -> list[str]:
    """All ERA5 file-prefix identifiers on disk (strip the "_<decade>s" tag)."""
    prefixes = {re.sub(r"_\d+s$", "", f.stem) for f in era5_dir.glob("*.grib")}
    return sorted(prefixes)


def discover_stations(promice_dir: Path) -> list[str]:
    """All station/site ids that have a "<id>_hour.csv" in ``promice_dir``."""
    return [
        p.stem.removesuffix("_hour") for p in sorted(promice_dir.glob("*_hour.csv"))
    ]


def aws_time_bounds(
    csv_path: Path, time_column: str
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Earliest / latest valid timestamp in ``csv_path``'s time column."""
    s = pd.read_csv(csv_path, usecols=[time_column])[time_column]
    t = pd.to_datetime(s, errors="coerce").dropna()
    if t.empty:
        raise ValueError(f"{csv_path.name}: no valid timestamps in '{time_column}'")
    return t.min(), t.max()


def precompute_one(
    station: str,
    var: str,
    promice_dir: Path,
    kind: str,
    era5_dir: Path,
    output_dir: Path,
    time_column: str,
    end_cap: pd.Timestamp | None = None,
) -> Path | None:
    """Sample + convert one ERA5 variable at one station; write its parquet."""
    station_csv = promice_dir / f"{station}_hour.csv"
    if not station_csv.exists():
        print(f"   SKIP {station}/{var}: {station_csv.name} not found", file=sys.stderr)
        return None

    lat, lon, _ = determine_location(station_csv, kind)
    aws_start, aws_end = aws_time_bounds(station_csv, time_column)

    try:
        da = open_era5_var(era5_dir, var, lat, lon)
    except FileNotFoundError as e:
        print(f"   SKIP {station}/{var}: {e}", file=sys.stderr)
        return None

    era5_times = pd.to_datetime(da["valid_time"].values)
    start = max(aws_start, era5_times.min())
    end = min(aws_end, era5_times.max())
    if end_cap is not None:
        end = min(end, end_cap)
    if start > end:
        print(
            f"   SKIP {station}/{var}: no AWS/ERA5 time overlap "
            f"(AWS {aws_start}..{aws_end}, ERA5 {era5_times.min()}..{era5_times.max()})",
            file=sys.stderr,
        )
        return None

    s, grid_lat, grid_lon = sample_nearest(da, lat, lon, start, end)
    s, conv = apply_unit_conversion(s, var)

    df = pd.DataFrame({time_column: pd.to_datetime(s.index), var: s.to_numpy()})
    out = output_dir / f"{var}_{station}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)

    print(
        f"   {out.name}: {len(df)} rows  "
        f"[{df[time_column].iloc[0]} .. {df[time_column].iloc[-1]}]  "
        f"grid=({grid_lat:.3f}, {grid_lon:.3f})  conv={conv or 'passthrough'}"
    )
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path, help="Path to TOML configuration file.")
    args = parser.parse_args(argv)

    if not args.config.exists():
        print(f"Config not found: {args.config}", file=sys.stderr)
        return 1

    cfg = load_config(args.config)
    base_dir = args.config.resolve().parent

    promice_dir = _resolve_input(cfg["promice_dir"], base_dir)
    era5_dir = _resolve_input(cfg["era5_dir"], base_dir)
    output_dir = _resolve_output_dir(cfg["output_dir"])
    if not promice_dir.is_dir():
        print(f"promice_dir not found: {cfg['promice_dir']}", file=sys.stderr)
        return 1
    if not era5_dir.is_dir():
        print(f"era5_dir not found: {cfg['era5_dir']}", file=sys.stderr)
        return 1

    variables = cfg.get("era5_variables") or discover_era5_vars(era5_dir)
    stations = cfg.get("stations") or discover_stations(promice_dir)
    time_column = cfg["time_column"]
    kind = cfg["kind"]
    end_cap = cfg["end_time"]

    print(
        f"Precomputing {len(variables)} var(s) x {len(stations)} station(s) "
        f"-> {output_dir}"
    )
    print(f"   variables: {variables}")
    print(f"   stations:  {stations}")
    if end_cap is not None:
        print(f"   end_time cap: {end_cap}")

    written = 0
    failed = 0
    for station in stations:
        print(f"\n[{station}]")
        for var in variables:
            try:
                if precompute_one(
                    station,
                    var,
                    promice_dir,
                    kind,
                    era5_dir,
                    output_dir,
                    time_column,
                    end_cap,
                ):
                    written += 1
            except Exception as e:
                failed += 1
                print(f"   FAILED {station}/{var}: {e}", file=sys.stderr)

    print(f"\nDone: wrote {written} parquet file(s), {failed} failed.")
    return 0 if failed == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
