"""Derive a point-level ERA5 twin series from existing point caches.

Some ERA5 -> AWS twins are multi-input derived quantities (e.g. relative
humidity from ``t2m`` + dewpoint ``d2m``) that ``etl_era5_point`` and
``align_era5`` do not compute. This script reads existing
``<input>_<station>.parquet`` point caches (written by ``etl_era5_point``,
values already in AWS-compatible units), computes a derived quantity via a
``conversion_era5`` recipe, and writes ``<name>_<station>.parquet`` in the
*same schema* (columns: ``time``, ``<name>``). ``align_era5`` then picks the
derived series up through its normal cache path -- no change to its ERA5
loading.

Configuration via TOML:

    points_dir  : str   directory of "<var>_<station>.parquet" caches; inputs
                        are read from here and outputs written here. Relative
                        paths resolve against the CWD (repo root).
    station     : str   station id (e.g. "LYN_L").
    time_column : str   optional, default "time".

    [[derived]]                  one or more derived outputs
    name   : str   output column name and "<name>_<station>.parquet" stem
    recipe : str   a key in RECIPES (below)
    inputs : list[str]   input cache variable names, in the recipe's arg order

Run:
    uv run python data_process/etl_era5/derive_era5_point.py path/to/config.toml
"""

from __future__ import annotations

import argparse
import sys
import tomllib
from functools import reduce
from pathlib import Path
from typing import Any, Callable

import pandas as pd
from conversion_era5 import (
    relative_humidity_water_from_celsius,
    upwelling_longwave_from_wm2,
    upwelling_shortwave_from_wm2,
    wind_direction_met,
    wind_speed,
)

# recipe name -> (function, number of inputs the function takes, in order)
RECIPES: dict[str, tuple[Callable[..., Any], int]] = {
    "relative_humidity_water": (relative_humidity_water_from_celsius, 2),
    "wind_speed": (wind_speed, 2),  # |u10, v10| -> 10 m wind speed (m s-1)
    "wind_direction": (wind_direction_met, 2),  # u10, v10 -> deg-from (met)
    "upwelling_shortwave": (upwelling_shortwave_from_wm2, 2),  # ssrd, ssr -> usr
    "upwelling_longwave": (upwelling_longwave_from_wm2, 2),  # strd, str -> ulr
}


def _resolve_points_dir(path_str: str) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (Path.cwd() / p).resolve()


def load_config(toml_path: Path) -> dict[str, Any]:
    with toml_path.open("rb") as f:
        cfg = tomllib.load(f)

    for key in ("points_dir", "station"):
        if key not in cfg:
            raise ValueError(f"{toml_path}: missing required key '{key}'")

    derived = cfg.get("derived")
    if not isinstance(derived, list) or not derived:
        raise ValueError(f"{toml_path}: expected one or more '[[derived]]' tables")
    for i, d in enumerate(derived):
        for key in ("name", "recipe", "inputs"):
            if key not in d:
                raise ValueError(f"{toml_path}: derived[{i}] missing key '{key}'")
        if d["recipe"] not in RECIPES:
            raise ValueError(
                f"{toml_path}: derived[{i}] unknown recipe '{d['recipe']}' "
                f"(known: {sorted(RECIPES)})"
            )
        _, n_args = RECIPES[d["recipe"]]
        if not isinstance(d["inputs"], list) or len(d["inputs"]) != n_args:
            raise ValueError(
                f"{toml_path}: derived[{i}] recipe '{d['recipe']}' needs "
                f"{n_args} inputs, got {d['inputs']!r}"
            )

    cfg.setdefault("time_column", "time")
    return cfg


def load_cache(points_dir: Path, var: str, station: str, time_col: str) -> pd.DataFrame:
    """Load a point cache as a ``[time_col, var]`` frame."""
    path = points_dir / f"{var}_{station}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"input cache not found: {path}")
    df = pd.read_parquet(path)
    if var not in df.columns:
        raise ValueError(f"{path.name}: missing column '{var}'")
    tcol = (
        time_col if time_col in df.columns else next(c for c in df.columns if c != var)
    )
    out = df[[tcol, var]].rename(columns={tcol: time_col})
    out[time_col] = pd.to_datetime(out[time_col])
    return out


def derive_one(
    d: dict[str, Any], points_dir: Path, station: str, time_col: str
) -> Path:
    fn, _ = RECIPES[d["recipe"]]
    inputs: list[str] = list(d["inputs"])
    frames = [load_cache(points_dir, v, station, time_col) for v in inputs]
    merged = (
        reduce(lambda a, b: a.merge(b, on=time_col, how="inner"), frames)
        .sort_values(time_col)
        .reset_index(drop=True)
    )

    name = d["name"]
    merged[name] = fn(*[merged[v].to_numpy() for v in inputs])
    out_df = merged[[time_col, name]]

    out_path = points_dir / f"{name}_{station}.parquet"
    out_df.to_parquet(out_path, index=False)
    print(
        f"   {out_path.name}: {len(out_df)} rows  "
        f"[{out_df[time_col].iloc[0]} .. {out_df[time_col].iloc[-1]}]  "
        f"{name}=[{out_df[name].min():.2f}, {out_df[name].max():.2f}]  "
        f"<- {d['recipe']}({', '.join(inputs)})"
    )
    return out_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path, help="Path to TOML configuration file.")
    args = parser.parse_args(argv)

    if not args.config.exists():
        print(f"Config not found: {args.config}", file=sys.stderr)
        return 1

    cfg = load_config(args.config)
    points_dir = _resolve_points_dir(cfg["points_dir"])
    if not points_dir.is_dir():
        print(f"points_dir not found: {points_dir}", file=sys.stderr)
        return 1

    station = cfg["station"]
    time_col = cfg["time_column"]
    derived = cfg["derived"]

    print(f"Deriving {len(derived)} series for station '{station}' in {points_dir}")
    failed = 0
    for d in derived:
        print(f"\n[{d['name']}]")
        try:
            derive_one(d, points_dir, station, time_col)
        except Exception as e:
            failed += 1
            print(f"   FAILED: {e}", file=sys.stderr)

    print(f"\nDone: {len(derived) - failed} ok, {failed} failed.")
    return 0 if failed == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
