"""Normalize raw IMAU AWS ``.tab`` files into PROMICE-shaped per-station CSVs.

IMAU PANGAEA ``.tab`` files (Smeets-etal_2022 K-transect; VanTiggelen-etal_2024)
have a free-text header block terminated by a line ``*/``, followed by a
tab-separated table whose first row is the column header and whose first column
is the timestamp. This stage rewrites them into the same canonical form the rest
of ``data_process`` already consumes for PROMICE l2:

    * a ``time`` column plus PROMICE-named variable columns (``t_u``, ``rh_u``,
      ``p_u``, ``wspd_u``, ``wdir_u``, ``dsr``, ``usr``, ``dlr``, ``ulr``, ...),
    * one ``<id>_hour.csv`` per station,
    * on a **continuous, gap-free grid at the native step**, gaps filled with
      ``NaN`` rows (PROMICE l2 convention — so ``find_longest_segments``,
      ``extract_aws``, ``inject_gaps`` behave identically),

plus a PROMICE-compatible ``AWS_stations_metadata.csv`` (``station_id`` +
``latitude_last_valid`` / ``longitude_last_valid`` / ``altitude_last_valid``)
so ``align_era5`` can resolve each station's location for ERA5 twinning.

Configuration (TOML)
--------------------
    output_dir : str          where to write ``<id>_hour.csv`` (e.g. data/imau_l2)
    metadata   : str          optional metadata filename (default
                              "AWS_stations_metadata.csv"), written into output_dir
    step       : str          optional pandas freq for the output grid (e.g.
                              "30min", "1h"); omit to infer each station's modal
                              positive timestamp diff

    [variables]               PROMICE column name -> source base-token (the text
    t_u    = "TTT"            before " [" in the .tab header, e.g. "TTT [°C]").
    rh_u   = "RH"             The FIRST source column whose base-token matches is
    ...                       used, so a base measurement is preferred over its
                              "(corrected ...)" variants.

    [[station]]
    id    = "S5"             output station id -> S5_hour.csv
    files = ["data/IMAU/.../K-transect_AWS5_*.tab"]   # globs and/or paths,
                                                       # concatenated in time
    # step  = "1h"           optional per-station grid (overrides global `step`)
    # lat / lon / alt = ...  optional overrides; else parsed from the .tab header

Run:
    uv run python data_process/ingest_imau/ingest_imau.py path/to/config.toml
"""

from __future__ import annotations

import argparse
import glob
import re
import sys
import tomllib
from io import StringIO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _resolve_glob(pattern: str, base_dir: Path) -> list[Path]:
    """Expand a file glob, trying cwd-relative first, then TOML-relative.

    Absolute patterns are globbed as-is. Relative patterns (which may contain
    ``*`` and so never ``exists()`` literally) are matched against the current
    working directory first (repo root), falling back to ``base_dir``.
    """
    p = Path(pattern)
    if p.is_absolute():
        return sorted(Path(h) for h in glob.glob(pattern))
    for root in (Path.cwd(), base_dir):
        hits = sorted(Path(h) for h in glob.glob(str(root / p)))
        if hits:
            return hits
    return []


def _resolve_dir(path_str: str, base_dir: Path) -> Path:
    """Resolve an output directory: cwd-relative (repo root) unless absolute."""
    p = Path(path_str)
    return p if p.is_absolute() else (Path.cwd() / p).resolve()


def base_token(col: str) -> str:
    """Leading variable token: 'TTT [°C] (corrected ...)' -> 'TTT'."""
    return re.split(r"\s*\[", col, maxsplit=1)[0].strip()


def read_tab(path: Path) -> tuple[pd.DataFrame, str]:
    """Read one .tab: return (data frame with parsed 'time', raw header text)."""
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines(keepends=True)
    try:
        end = next(i for i, ln in enumerate(lines) if ln.strip() == "*/")
    except StopIteration as e:
        raise ValueError(f"{path.name}: no '*/' header terminator found") from e
    header_text = "".join(lines[: end + 1])
    df = pd.read_csv(StringIO("".join(lines[end + 1 :])), sep="\t")
    df = df.rename(columns={df.columns[0]: "time"})
    df["time"] = pd.to_datetime(df["time"], errors="coerce")
    df = df.dropna(subset=["time"]).sort_values("time").reset_index(drop=True)
    return df, header_text


def select_rename(df: pd.DataFrame, variables: dict[str, str]) -> pd.DataFrame:
    """Keep 'time' + the first source column matching each mapped base-token."""
    out = pd.DataFrame({"time": df["time"]})
    for promice_name, token in variables.items():
        src = next((c for c in df.columns if base_token(c) == token), None)
        out[promice_name] = df[src] if src is not None else np.nan
    return out


_COORD_RE = {
    "lat": re.compile(r"LATITUDE:\s*(-?\d+\.?\d*)"),
    "lon": re.compile(r"LONGITUDE:\s*(-?\d+\.?\d*)"),
    "alt": re.compile(r"ELEVATION:\s*(-?\d+\.?\d*)"),
}


def parse_coords(header_text: str) -> dict[str, float | None]:
    """Pull lat/lon/elevation from the .tab header (first match of each)."""
    out: dict[str, float | None] = {}
    for key, rx in _COORD_RE.items():
        m = rx.search(header_text)
        out[key] = float(m.group(1)) if m else None
    return out


def regularize(df: pd.DataFrame, step: pd.Timedelta) -> tuple[pd.DataFrame, int]:
    """Reindex onto a continuous [min,max] grid at ``step``; NaN-fill gaps.

    Returns (regular frame, n_offgrid_rows_dropped). Off-grid timestamps (not a
    multiple of ``step`` from the start) cannot land on the grid and are dropped.
    """
    df = df.drop_duplicates(subset="time", keep="first").set_index("time")
    full = pd.date_range(df.index.min(), df.index.max(), freq=step)
    n_offgrid = int((~df.index.isin(full)).sum())
    out = df.reindex(full)
    out.index.name = "time"
    return out.reset_index(), n_offgrid


def infer_step(df: pd.DataFrame) -> pd.Timedelta:
    d = df["time"].diff().dropna()
    d = d[d > pd.Timedelta(0)]
    if d.empty:
        raise ValueError("cannot infer step: <2 valid timestamps")
    return d.mode().iloc[0]


def load_config(toml_path: Path) -> dict[str, Any]:
    with toml_path.open("rb") as f:
        cfg = tomllib.load(f)

    variables = cfg.get("variables")
    if not isinstance(variables, dict) or not variables:
        raise ValueError(f"{toml_path}: '[variables]' must be a non-empty table")

    stations = cfg.get("station")
    if not isinstance(stations, list) or not stations:
        raise ValueError(f"{toml_path}: expected one or more '[[station]]' tables")
    for i, s in enumerate(stations):
        if "id" not in s:
            raise ValueError(f"{toml_path}: station[{i}] missing 'id'")
        if not isinstance(s.get("files"), list) or not s["files"]:
            raise ValueError(
                f"{toml_path}: station[{i}].files must be a non-empty list"
            )

    if "output_dir" not in cfg:
        raise ValueError(f"{toml_path}: 'output_dir' is required")
    cfg.setdefault("metadata", "AWS_stations_metadata.csv")
    return cfg


def process_station(
    station: dict[str, Any],
    variables: dict[str, str],
    step_cfg: str | None,
    base_dir: Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    paths: list[Path] = []
    for pat in station["files"]:
        paths.extend(_resolve_glob(pat, base_dir))
    if not paths:
        raise FileNotFoundError(
            f"station {station['id']}: no files matched {station['files']}"
        )

    frames: list[pd.DataFrame] = []
    first_header = ""
    for p in paths:
        df, header = read_tab(p)
        if not first_header:
            first_header = header
        frames.append(select_rename(df, variables))

    combined = (
        pd.concat(frames, ignore_index=True).sort_values("time").reset_index(drop=True)
    )
    # Per-station `step` overrides the global one; coarsening (e.g. 30min -> 1h)
    # drops the off-grid samples (reported as `offgrid_dropped`).
    step_str = station.get("step", step_cfg)
    step = pd.Timedelta(step_str) if step_str else infer_step(combined)
    regular, n_offgrid = regularize(combined, step)

    coords = parse_coords(first_header)
    meta = {
        "station_id": station["id"],
        "latitude_last_valid": station.get("lat", coords["lat"]),
        "longitude_last_valid": station.get("lon", coords["lon"]),
        "altitude_last_valid": station.get("alt", coords["alt"]),
    }

    var_cols = list(variables)
    filled = regular[var_cols].notna().any(axis=1).sum()
    info = {
        "id": station["id"],
        "n_files": len(paths),
        "step": step,
        "rows": len(regular),
        "rows_with_data": int(filled),
        "offgrid_dropped": n_offgrid,
        "start": regular["time"].iloc[0],
        "end": regular["time"].iloc[-1],
    }
    return regular, {"meta": meta, "info": info}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path, help="Path to TOML configuration file.")
    args = parser.parse_args(argv)

    if not args.config.exists():
        print(f"Config not found: {args.config}", file=sys.stderr)
        return 1

    cfg = load_config(args.config)
    base_dir = args.config.resolve().parent
    variables: dict[str, str] = cfg["variables"]
    step_cfg: str | None = cfg.get("step")
    out_dir = _resolve_dir(cfg["output_dir"], base_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Ingesting {len(cfg['station'])} station(s) -> {out_dir}")
    metadata_rows: list[dict[str, Any]] = []
    failed = 0
    for station in cfg["station"]:
        try:
            df, result = process_station(station, variables, step_cfg, base_dir)
        except Exception as e:
            failed += 1
            print(f"  FAILED {station.get('id', '?')}: {e}", file=sys.stderr)
            continue
        out_path = out_dir / f"{result['info']['id']}_hour.csv"
        df.to_csv(out_path, index=False)
        metadata_rows.append(result["meta"])
        i = result["info"]
        offgrid = (
            f", {i['offgrid_dropped']} off-grid dropped" if i["offgrid_dropped"] else ""
        )
        print(
            f"  {i['id']:7s} {i['n_files']:2d} file(s) step={i['step']} "
            f"{i['start']:%Y-%m-%d}..{i['end']:%Y-%m-%d}  "
            f"{i['rows']:,} rows ({i['rows_with_data']:,} with data{offgrid}) -> {out_path.name}"
        )

    if metadata_rows:
        meta_path = out_dir / cfg["metadata"]
        cols = [
            "station_id",
            "latitude_last_valid",
            "longitude_last_valid",
            "altitude_last_valid",
        ]
        new = pd.DataFrame(metadata_rows, columns=cols)
        # Upsert by station_id so separate collection configs (e.g. K-transect
        # then Van Tiggelen) accumulate into one shared metadata file.
        if meta_path.exists():
            old = pd.read_csv(meta_path)
            old = old[~old["station_id"].isin(new["station_id"])]
            new = pd.concat([old, new], ignore_index=True)[cols]
        new.to_csv(meta_path, index=False)
        print(f"  metadata -> {meta_path} ({len(new)} stations)")

    print(f"\nDone: {len(metadata_rows)} ok, {failed} failed.")
    return 0 if failed == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
