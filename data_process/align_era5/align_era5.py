"""Align ERA5 reanalysis to a PROMICE AWS slice.

Given an `[extract]` block (same fields as one `[[extract]]` in extract_aws's
TOML) plus a list of `era5_variables`, this script:

    1. extracts the PROMICE slice for the requested file/variables/[start, end]
       via ``extract_aws.extract_slice``;
    2. reads the station/site location from the metadata sibling CSV
       (``latitude_last_valid``/``longitude_last_valid``);
    3. for each ERA5 variable, loads the converted series over [start, end] --
       preferring the precomputed point cache ``<era5_var>_<station>.parquet``
       under ``era5_points_dir`` (values already unit-converted by
       ``etl_era5_point``), and falling back to opening
       ``<era5_var>_*.grib`` under ``era5_dir`` and sampling the nearest grid
       cell (no interpolation) when the cache file is absent;
    4. applies the in-place ERA5 -> AWS unit conversion for that variable
       (K -> degC, Pa -> hPa, J m-2 hr-1 -> W m-2) so the appended values
       are directly comparable to the PROMICE columns; variables already in
       AWS-compatible units (u10, v10, mslhf, msshf) pass through;
    5. left-joins the converted ERA5 columns onto each row of the PROMICE
       slice and writes one CSV.

Multi-input derived quantities (RH, wind speed/direction, upwelling SW/LW,
specific humidity) are not applied here — drive them downstream with the
helpers in ``etl_era5.conversion_era5`` once the relevant ERA5
columns are present in the joined output.

Location is resolved from the metadata file sibling to the PROMICE CSV:

    "station" (l2): ``AWS_stations_metadata.csv`` keyed on ``station_id``.
    "site"    (l3): ``AWS_sites_metadata.csv``    keyed on ``site_id``.

TOML keys (required):
    promice_site_or_station : str          "station" (l2) or "site" (l3)
    era5_dir                : str          directory of "<era5_var>_*.grib" files
    era5_variables          : list[str]    GRIB shortNames to align
    [extract]                              one block (same as extract_aws):
        file        : str          PROMICE CSV path
        variables   : list[str]    PROMICE columns to keep
        start       : str          inclusive start timestamp
        end         : str          inclusive end timestamp
        time_column : str          optional, default "time"

TOML keys (optional):
    era5_points_dir : str   directory of precomputed "<var>_<station>.parquet"
                            point caches (default "data/era5_points"); used in
                            preference to era5_dir when a matching file exists.
    interpolate_era5_to_grid : bool   time-interpolate the hourly ERA5 columns
                            onto the (possibly finer, e.g. 30-min) AWS grid
                            instead of exact-join (default false).
    output          : str   override default combined output path; ignored when
            emit_split is true. (default: <stem>__<start>__<end>_with_era5.csv
            next to the TOML)
    emit_split      : bool   write the AWS-only and ERA5-only columns as two
                             row-aligned CSVs *instead of* the combined CSV (the
                             combined is a redundant inner-join of the two).
                             Requires output_aws + output_era5.
    output_aws      : str    path for the AWS-columns CSV (with emit_split).
    output_era5     : str    path for the ERA5-columns CSV (with emit_split).

Run:
    uv run python data_process/align_era5/align_era5.py path/to/config.toml
"""

from __future__ import annotations

import argparse
import sys
import tomllib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr

# Make sibling `extract_aws` and `etl_era5` modules importable when
# running this file directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from etl_era5.conversion_era5 import (  # noqa: E402
    celsius_from_kelvin,
    hpa_from_pa,
    wm2_from_jm2_hourly,
)
from extract_aws.extract_aws import extract_slice  # noqa: E402

# Map TOML `era5_variables` entry (also the GRIB filename prefix and output
# column name) to a (conversion_fn, description) pair. Variables not listed
# here pass through unconverted (already in AWS-compatible units, or unit is
# ambiguous and should be handled manually).
ERA5_UNIT_CONVERSIONS: dict[str, tuple[Any, str]] = {
    "t2m": (celsius_from_kelvin, "K -> degC"),
    "d2m": (celsius_from_kelvin, "K -> degC"),
    "skt": (celsius_from_kelvin, "K -> degC"),
    "sp": (hpa_from_pa, "Pa -> hPa"),
    "ssrd": (wm2_from_jm2_hourly, "J m-2 hr-1 -> W m-2"),
    "strd": (wm2_from_jm2_hourly, "J m-2 hr-1 -> W m-2"),
    "ssr": (wm2_from_jm2_hourly, "J m-2 hr-1 -> W m-2"),
    "str": (wm2_from_jm2_hourly, "J m-2 hr-1 -> W m-2"),
    # slhf/sshf verified as accumulated 'J m-2' (GRIB stepType=accum) for this
    # dataset -- the accumulated fields, not the mean-flux mslhf/msshf.
    "slhf": (wm2_from_jm2_hourly, "J m-2 hr-1 -> W m-2"),
    "sshf": (wm2_from_jm2_hourly, "J m-2 hr-1 -> W m-2"),
}


def apply_unit_conversion(s: pd.Series, era5_var: str) -> tuple[pd.Series, str | None]:
    """Return ``s`` with the registered ERA5 -> AWS unit conversion applied.

    If ``era5_var`` is not in ``ERA5_UNIT_CONVERSIONS`` the series is
    returned unchanged with ``None`` as the description.
    """
    entry = ERA5_UNIT_CONVERSIONS.get(era5_var)
    if entry is None:
        return s, None
    fn, desc = entry
    converted = fn(s)
    converted.name = s.name
    return converted, desc


# --------------------------------------------------------------------------- #
# path + config helpers
# --------------------------------------------------------------------------- #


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


PROMICE_KIND = {
    "station": {
        "metadata_file": "AWS_stations_metadata.csv",
        "metadata_id_col": "station_id",
    },
    "site": {
        "metadata_file": "AWS_sites_metadata.csv",
        "metadata_id_col": "site_id",
    },
}


def load_config(toml_path: Path) -> dict[str, Any]:
    with toml_path.open("rb") as f:
        cfg = tomllib.load(f)

    for key in ("promice_site_or_station", "era5_dir", "era5_variables", "extract"):
        if key not in cfg:
            raise ValueError(f"{toml_path}: missing required key '{key}'")

    if not isinstance(cfg["era5_variables"], list) or not cfg["era5_variables"]:
        raise ValueError(f"{toml_path}: 'era5_variables' must be a non-empty list")

    cfg.setdefault("era5_points_dir", "data/era5_points")

    extract = cfg["extract"]
    if not isinstance(extract, dict):
        raise ValueError(f"{toml_path}: '[extract]' must be a table")
    for key in ("file", "variables", "start", "end"):
        if key not in extract:
            raise ValueError(f"{toml_path}: [extract] missing required key '{key}'")
    if not isinstance(extract["variables"], list) or not extract["variables"]:
        raise ValueError(f"{toml_path}: [extract].variables must be a non-empty list")
    extract.setdefault("time_column", "time")

    kind = str(cfg["promice_site_or_station"]).lower()
    if kind not in PROMICE_KIND:
        raise ValueError(
            f"{toml_path}: 'promice_site_or_station' must be 'station' or 'site' "
            f"(got '{cfg['promice_site_or_station']}')"
        )
    if cfg.get("emit_split"):
        for key in ("output_aws", "output_era5"):
            if key not in cfg:
                raise ValueError(f"{toml_path}: emit_split=true requires '{key}'")

    cfg["_kind"] = kind
    return cfg


# --------------------------------------------------------------------------- #
# PROMICE: location lookup
# --------------------------------------------------------------------------- #


def determine_location(promice_path: Path, kind: str) -> tuple[float, float, str]:
    """Return (lat, lon, source_description) from the metadata sibling CSV."""
    spec = PROMICE_KIND[kind]
    metadata_path = promice_path.parent / spec["metadata_file"]
    identifier = promice_path.stem.removesuffix("_hour")

    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Metadata file not found: {metadata_path} (needed to look up "
            f"'{identifier}' for kind={kind})."
        )

    m = pd.read_csv(metadata_path)
    id_col = spec["metadata_id_col"]
    if id_col not in m.columns:
        raise ValueError(f"{metadata_path.name}: missing id column '{id_col}'")
    for col in ("latitude_last_valid", "longitude_last_valid"):
        if col not in m.columns:
            raise ValueError(f"{metadata_path.name}: missing column '{col}'")

    row = m[m[id_col].astype(str) == identifier]
    if row.empty:
        raise ValueError(
            f"No row for '{identifier}' (column '{id_col}') in {metadata_path.name}."
        )

    r = row.iloc[0]
    lat = r["latitude_last_valid"]
    lon = r["longitude_last_valid"]
    if pd.isna(lat) or pd.isna(lon):
        raise ValueError(
            f"{metadata_path.name}: latitude_last_valid/longitude_last_valid is NaN "
            f"for '{identifier}'."
        )

    return (
        float(lat),
        float(lon),
        f"{spec['metadata_file']} latitude_last_valid/longitude_last_valid",
    )


# --------------------------------------------------------------------------- #
# ERA5: open + sample nearest grid cell
# --------------------------------------------------------------------------- #


def _spatial_box(
    da: xr.DataArray, lat: float, lon: float, margin: float = 1.0
) -> xr.DataArray:
    """Slice ``da`` to a small spatial box around (lat, lon).

    Handles ascending/descending coords and 0..360 vs -180..180 longitude.
    """
    lats = da["latitude"].values
    if lats[0] > lats[-1]:
        lat_slice = slice(lat + margin, lat - margin)
    else:
        lat_slice = slice(lat - margin, lat + margin)

    lons = da["longitude"].values
    lon_use = lon
    if float(lons.max()) > 180 and lon < 0:
        lon_use = lon + 360
    elif float(lons.min()) < 0 and lon > 180:
        lon_use = lon - 360

    if lons[0] > lons[-1]:
        lon_slice = slice(lon_use + margin, lon_use - margin)
    else:
        lon_slice = slice(lon_use - margin, lon_use + margin)

    return da.sel(latitude=lat_slice, longitude=lon_slice)


def open_era5_var(
    era5_dir: Path, era5_var: str, lat: float, lon: float
) -> xr.DataArray:
    files = sorted(era5_dir.glob(f"{era5_var}_*.grib"))
    if not files:
        raise FileNotFoundError(f"No GRIB files for '{era5_var}' in {era5_dir}")

    backend_kwargs = {"time_dims": ["valid_time"]}
    parts: list[xr.DataArray] = []
    for f in files:
        ds = xr.open_dataset(f, engine="cfgrib", backend_kwargs=backend_kwargs)
        if era5_var in ds.data_vars:
            da = ds[era5_var]
        else:
            v0 = list(ds.data_vars)[0]
            print(
                f"   note: '{era5_var}' not in {f.name}; using '{v0}'", file=sys.stderr
            )
            da = ds[v0].rename(era5_var)
        da = _spatial_box(da, lat, lon)
        parts.append(da.load())

    combined = parts[0] if len(parts) == 1 else xr.concat(parts, dim="valid_time")
    combined = combined.sortby("valid_time")
    _, uniq = np.unique(combined["valid_time"].values, return_index=True)
    return combined.isel(valid_time=np.sort(uniq))


def sample_nearest(
    da: xr.DataArray,
    lat: float,
    lon: float,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> tuple[pd.Series, float, float]:
    """Sample ``da`` at the nearest grid cell to (lat, lon)."""
    lon_use = lon
    if float(da["longitude"].max()) > 180 and lon < 0:
        lon_use = lon + 360

    point = da.sel(latitude=lat, longitude=lon_use, method="nearest")
    point = point.sel(valid_time=slice(start, end))

    grid_lat = float(point["latitude"].values)
    grid_lon = float(point["longitude"].values)
    times = pd.to_datetime(point["valid_time"].values)
    return pd.Series(point.values, index=times, name=da.name), grid_lat, grid_lon


def load_era5_series(
    era5_var: str,
    station: str,
    points_dir: Path,
    era5_dir: Path,
    lat: float,
    lon: float,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> tuple[pd.Series, str]:
    """Converted ERA5 series for ``era5_var`` over [start, end].

    Prefers the precomputed point cache ``<era5_var>_<station>.parquet`` under
    ``points_dir`` (values already unit-converted by ``etl_era5_point``);
    falls back to sampling the nearest GRIB cell and converting when the cache
    file is absent. Returns (series indexed by time, source description).
    """
    cache = points_dir / f"{era5_var}_{station}.parquet"
    if cache.exists():
        cdf = pd.read_parquet(cache)
        tcol = next(c for c in cdf.columns if c != era5_var)
        idx = pd.to_datetime(cdf[tcol].to_numpy())
        s = pd.Series(cdf[era5_var].to_numpy(), index=idx, name=era5_var)
        s = s[(s.index >= start) & (s.index <= end)]
        return s, f"cache ({cache.name})"

    da = open_era5_var(era5_dir, era5_var, lat, lon)
    s, grid_lat, grid_lon = sample_nearest(da, lat, lon, start, end)
    s, _ = apply_unit_conversion(s, era5_var)
    return s, f"grib (nearest cell {grid_lat:.3f}, {grid_lon:.3f})"


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path, help="Path to TOML configuration file.")
    args = parser.parse_args(argv)

    if not args.config.exists():
        print(f"Config not found: {args.config}", file=sys.stderr)
        return 1

    cfg = load_config(args.config)
    base_dir = args.config.resolve().parent

    extract_cfg = cfg["extract"]
    promice_path = _resolve_input(extract_cfg["file"], base_dir)
    if not promice_path.exists():
        print(f"PROMICE file not found: {extract_cfg['file']}", file=sys.stderr)
        return 1
    era5_dir = _resolve_input(cfg["era5_dir"], base_dir)
    if not era5_dir.is_dir():
        print(f"era5_dir not found: {cfg['era5_dir']}", file=sys.stderr)
        return 1
    points_dir = _resolve_input(cfg["era5_points_dir"], base_dir)

    time_col = extract_cfg["time_column"]
    label = cfg["promice_site_or_station"]
    start = pd.to_datetime(extract_cfg["start"])
    end = pd.to_datetime(extract_cfg["end"])

    lat, lon, src = determine_location(promice_path, cfg["_kind"])
    print(f"   {label} location: lat={lat:.5f}, lon={lon:.5f}  (source: {src})")

    print(f"Extracting slice from {promice_path}")
    df = extract_slice(
        promice_path, list(extract_cfg["variables"]), start, end, time_col
    )
    print(f"   slice: {len(df)} rows, cols={list(df.columns)}  [{start} .. {end}]")

    station = promice_path.stem.removesuffix("_hour")
    era5_vars: list[str] = list(cfg["era5_variables"])
    print(f"   era5_variables: {era5_vars}")

    era5_series: dict[str, pd.Series] = {}
    for era5_var in era5_vars:
        print(f"\n[era5] {era5_var}")
        try:
            s, source = load_era5_series(
                era5_var, station, points_dir, era5_dir, lat, lon, start, end
            )
        except FileNotFoundError as e:
            print(f"   SKIP: {e}", file=sys.stderr)
            continue

        col = era5_var if era5_var not in df.columns else f"era5_{era5_var}"
        s.name = col
        era5_series[col] = s
        print(f"   source: {source}")
        print(
            f"   {len(s)} timesteps -> col '{col}'  "
            f"(era5 coverage: {s.index.min()} .. {s.index.max()})"
        )

    if not era5_series:
        print("No ERA5 variables successfully extracted.", file=sys.stderr)
        return 2

    era5_df = pd.concat(era5_series.values(), axis=1).reset_index()
    era5_df = era5_df.rename(columns={"index": time_col})

    if cfg.get("interpolate_era5_to_grid"):
        # ERA5 is hourly; when the AWS slice is finer (e.g. 30-min), exact-join
        # leaves the off-hour rows NaN. Time-interpolate each ERA5 column onto
        # the AWS timestamps instead (no extrapolation past ERA5 coverage).
        aws_times = pd.DatetimeIndex(df[time_col])
        e = era5_df.set_index(time_col)
        e = (
            e.reindex(e.index.union(aws_times))
            .interpolate(method="time", limit_area="inside")
            .reindex(aws_times)
        )
        era5_df = e.reset_index(names=time_col)
        print(f"   interpolated {len(era5_series)} era5 col(s) onto the AWS grid")

    out_df = df.merge(era5_df, on=time_col, how="left")

    if cfg.get("emit_split"):
        # The split files are the deliverable; the combined view is redundant
        # (an inner join of the two on `time`), so it is not written.
        aws_cols = [time_col, *extract_cfg["variables"]]
        era5_cols = [time_col, *era5_series.keys()]
        aws_out = _resolve_output(cfg["output_aws"], base_dir)
        era5_out = _resolve_output(cfg["output_era5"], base_dir)
        for p in (aws_out, era5_out):
            p.parent.mkdir(parents=True, exist_ok=True)
        out_df[aws_cols].to_csv(aws_out, index=False)
        out_df[era5_cols].to_csv(era5_out, index=False)
        print(
            f"\nWrote split ({len(out_df)} rows): "
            f"{aws_out} ({len(aws_cols) - 1} aws cols) + "
            f"{era5_out} ({len(era5_cols) - 1} era5 cols)"
        )
        return 0

    if "output" in cfg:
        out = _resolve_output(cfg["output"], base_dir)
    else:
        name = f"{promice_path.stem}__{_ts_filename(start)}__{_ts_filename(end)}_with_era5.csv"
        out = base_dir / name
    out.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out, index=False)
    print(
        f"\nWrote: {out}  "
        f"({len(out_df)} rows, {len(out_df.columns)} cols, "
        f"{len(era5_series)} era5 cols appended)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
