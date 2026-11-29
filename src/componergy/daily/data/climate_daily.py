import calendar
import functools
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import xarray as xr

from componergy.daily import config
from componergy.daily.data import atomic, fetch

RAW_DIR = config.REPO_ROOT / "data" / "raw" / "climate"
CA_DIR = config.REPO_ROOT / "data" / "intermediate" / "nclimgrid-ca"
LEGACY_MANIFEST = config.REPO_ROOT / "data" / "download_manifest.json"
REFERENCE_CA = CA_DIR / "ca-ncdd-202401-grd-scaled.nc"

BASE_URL = "https://www.ncei.noaa.gov/data/nclimgrid-daily/access/grids"
NEW_DIR = config.DATA_RAW / "climate_new"
CURRENT_DIR = config.DATA_RAW / "climate_current"
CA_OUT_DIR = config.DATA_INTERMEDIATE / "climate_ca"

COMPLETENESS_PATH = config.DATA_PROCESSED / "climate_audit_completeness.csv"
STALENESS_PATH = config.DATA_PROCESSED / "climate_audit_staleness.csv"
REVISIONS_PATH = config.DATA_PROCESSED / "climate_audit_revisions.csv"

VARS = ("tmax", "tmin", "prcp", "tavg")
NAN_VARS = ("tmax", "tmin", "prcp")
FILE_PATTERN = re.compile(r"^ncdd-(\d{6})-grd-scaled\.nc$")
VERSION_MONTHS = ("202606", "202607", "202608", "202609")
NEW_MONTH = "202609"

HEAD_WORKERS = 4
HEAD_PAUSE_SECONDS = 0.2
HEAD_RETRIES = 5
HEAD_BACKOFF = 2.0
HEAD_TIMEOUT = 60

REVISION_MAX_MONTHS = 60
REVISION_YEARS = range(2015, 2026)
REVISION_THRESHOLD = 0.01
COORD_ATOL = 1e-5


def _raw_name(yyyymm):
    return f"ncdd-{yyyymm}-grd-scaled.nc"


def _ca_name(yyyymm):
    return f"ca-ncdd-{yyyymm}-grd-scaled.nc"


def _url(yyyymm, name):
    return f"{BASE_URL}/{yyyymm[:4]}/{name}"


def _require(condition, message):
    if not condition:
        raise AssertionError(message)


def list_local_months(directory=None):
    directory = RAW_DIR if directory is None else Path(directory)
    months = []
    for path in directory.iterdir():
        match = FILE_PATTERN.match(path.name)
        if match:
            months.append(match.group(1))
    return sorted(months)


def expected_days(yyyymm):
    year, month = int(yyyymm[:4]), int(yyyymm[4:])
    start = pd.Timestamp(year=year, month=month, day=1)
    return pd.date_range(start, periods=calendar.monthrange(year, month)[1], freq="D")


def time_axis_exact(times, yyyymm):
    axis = pd.DatetimeIndex(np.asarray(times)).normalize()
    expected = expected_days(yyyymm)
    return len(axis) == len(expected) and bool((axis == expected).all())


def _list_ca_months():
    months = []
    for path in CA_DIR.iterdir():
        match = re.match(r"^ca-ncdd-(\d{6})-grd-scaled\.nc$", path.name)
        if match:
            months.append(match.group(1))
    return sorted(months)


@functools.lru_cache(maxsize=4)
def _load_reference(path):
    with xr.open_dataset(path) as ds:
        lat = ds["lat"].values.copy()
        lon = ds["lon"].values.copy()
        land = ds["tmax"].notnull().any("time").values.copy()
        grid_mapping = ds["spatial_ref"].variable.copy(deep=True) if "spatial_ref" in ds else None
    return lat, lon, land, grid_mapping


def _reference():
    return _load_reference(str(REFERENCE_CA))


def _check_raw(yyyymm):
    path = RAW_DIR / _raw_name(yyyymm)
    if not path.exists():
        return {"n_days": 0, "time_ok": False, "vars_ok": False}
    with xr.open_dataset(path) as ds:
        return {
            "n_days": int(ds.sizes["time"]),
            "time_ok": time_axis_exact(ds["time"].values, yyyymm),
            "vars_ok": all(v in ds.data_vars for v in VARS),
        }


def _check_ca(yyyymm):
    empty = {
        "vars_ok": False,
        "ca_file_ok": False,
        **{f"nan_frac_{v}": np.nan for v in NAN_VARS},
    }
    path = CA_DIR / _ca_name(yyyymm)
    if not path.exists():
        return empty
    lat, lon, land, _ = _reference()
    try:
        with xr.open_dataset(path) as ds:
            vars_ok = all(v in ds.data_vars for v in VARS)
            time_ok = time_axis_exact(ds["time"].values, yyyymm)
            grid_ok = (
                ds["lat"].size == lat.size
                and ds["lon"].size == lon.size
                and np.allclose(ds["lat"].values, lat, atol=COORD_ATOL)
                and np.allclose(ds["lon"].values, lon, atol=COORD_ATOL)
            )
            fractions = {}
            if vars_ok and grid_ok:
                n_land = int(land.sum())
                for v in NAN_VARS:
                    values = ds[v].values[:, land]
                    fractions[f"nan_frac_{v}"] = float(np.isnan(values).sum() / values.size) if n_land else np.nan
    except Exception:
        return empty
    result = {**empty, **fractions}
    result["vars_ok"] = vars_ok
    result["ca_file_ok"] = bool(vars_ok and time_ok and grid_ok)
    return result


def audit_completeness():
    raw_months = list_local_months()
    months = sorted(set(raw_months) | set(_list_ca_months()))
    rows = []
    for yyyymm in months:
        raw = _check_raw(yyyymm)
        ca = _check_ca(yyyymm)
        rows.append(
            {
                "yyyymm": yyyymm,
                "n_days": raw["n_days"],
                "expected_days": len(expected_days(yyyymm)),
                "vars_ok": bool(raw["vars_ok"] and ca["vars_ok"]),
                "nan_frac_tmax": ca["nan_frac_tmax"],
                "nan_frac_tmin": ca["nan_frac_tmin"],
                "nan_frac_prcp": ca["nan_frac_prcp"],
                "ca_file_ok": ca["ca_file_ok"],
                "raw_time_ok": raw["time_ok"],
            }
        )
    df = pd.DataFrame(rows)
    atomic.write_csv(df, COMPLETENESS_PATH, index=False)
    failing = df[
        (df["n_days"] != df["expected_days"])
        | ~df["raw_time_ok"]
        | ~df["vars_ok"]
        | ~df["ca_file_ok"]
    ]
    print(f"[completeness] months: {len(df)}")
    print(f"[completeness] months failing any check: {len(failing)}")
    for row in failing.itertuples():
        print(
            f"[completeness]   {row.yyyymm} n_days={row.n_days}/{row.expected_days} "
            f"raw_time_ok={row.raw_time_ok} vars_ok={row.vars_ok} ca_file_ok={row.ca_file_ok}"
        )
    for v in NAN_VARS:
        column = df[f"nan_frac_{v}"]
        print(f"[completeness] nan_frac_{v}: min={column.min():.6f} max={column.max():.6f}")
    return df


def _head(url):
    last_error = None
    for attempt in range(HEAD_RETRIES + 1):
        if attempt:
            time.sleep(HEAD_BACKOFF ** (attempt - 1))
        try:
            response = requests.head(
                url,
                headers={"User-Agent": fetch.USER_AGENT, "Accept-Encoding": "identity"},
                allow_redirects=True,
                timeout=HEAD_TIMEOUT,
            )
        except (requests.ConnectionError, requests.Timeout) as exc:
            last_error = exc
            continue
        status = response.status_code
        headers = response.headers
        response.close()
        if status == 404:
            raise fetch.DatasetNotAvailableError(f"404 Not Found: {url}")
        if status == 429 or status >= 500:
            last_error = requests.HTTPError(f"HTTP {status} for {url}")
            continue
        if status >= 400:
            raise requests.HTTPError(f"HTTP {status} for {url}")
        return headers
    raise last_error


def compare_staleness(local_bytes, server_bytes, server_last_modified, local_downloaded_at):
    bytes_equal = server_bytes is not None and not pd.isna(server_bytes) and int(server_bytes) == int(local_bytes)
    server_time = pd.to_datetime(server_last_modified, utc=True, errors="coerce") if server_last_modified else pd.NaT
    local_time = pd.to_datetime(local_downloaded_at, utc=True, errors="coerce") if local_downloaded_at else pd.NaT
    server_newer = bool(not pd.isna(server_time) and not pd.isna(local_time) and server_time > local_time)
    return bool(bytes_equal), server_newer


def _legacy_download_times():
    with open(LEGACY_MANIFEST, encoding="utf-8") as handle:
        entries = json.load(handle)
    latest = {}
    for entry in entries:
        name = Path(entry["destination"]).name
        if not FILE_PATTERN.match(name):
            continue
        stamp = pd.to_datetime(entry["downloaded_at"], utc=True)
        if name not in latest or stamp > latest[name]:
            latest[name] = stamp
    return latest


def _staleness_row(yyyymm, downloaded):
    name = _raw_name(yyyymm)
    local_bytes = (RAW_DIR / name).stat().st_size
    local_time = downloaded.get(name)
    server_bytes = None
    server_modified = None
    error = None
    try:
        headers = _head(_url(yyyymm, name))
        length = headers.get("Content-Length")
        server_bytes = int(length) if length is not None else None
        server_modified = headers.get("Last-Modified")
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    time.sleep(HEAD_PAUSE_SECONDS)
    local_iso = local_time.isoformat() if local_time is not None else None
    bytes_equal, server_newer = compare_staleness(local_bytes, server_bytes, server_modified, local_iso)
    return {
        "yyyymm": yyyymm,
        "local_bytes": local_bytes,
        "server_bytes": server_bytes,
        "bytes_equal": bytes_equal,
        "server_last_modified": server_modified,
        "local_downloaded_at": local_iso,
        "server_newer": server_newer,
        "_error": error,
    }


def flagged_months(df):
    return df[(~df["bytes_equal"].astype(bool)) | df["server_newer"].astype(bool)]


def audit_staleness():
    months = list_local_months()
    downloaded = _legacy_download_times()
    with ThreadPoolExecutor(max_workers=HEAD_WORKERS) as pool:
        rows = list(pool.map(lambda m: _staleness_row(m, downloaded), months))
    full = pd.DataFrame(rows)
    df = full.drop(columns="_error")
    df["server_bytes"] = df["server_bytes"].astype("Int64")
    atomic.write_csv(df, STALENESS_PATH, index=False)
    errors = full[full["_error"].notna()]
    print(f"[staleness] months checked: {len(df)}")
    print(f"[staleness] HEAD requests failed: {len(errors)}")
    for _, row in errors.iterrows():
        print(f"[staleness]   {row['yyyymm']} {row['_error']}")
    flagged = flagged_months(df)
    print(f"[staleness] months with differing bytes or newer server file: {len(flagged)}")
    for year, group in flagged.groupby(flagged["yyyymm"].str[:4]):
        details = []
        for row in group.itertuples():
            tags = []
            if not row.bytes_equal:
                tags.append("bytes")
            if row.server_newer:
                tags.append("newer")
            details.append(f"{row.yyyymm[4:]}({'+'.join(tags)})")
        print(f"[staleness]   {year}: {len(group)} months: {' '.join(details)}")
    return df


def fetch_version_files():
    contents = {}
    for yyyymm in VERSION_MONTHS:
        name = f"ncdd-{yyyymm}-version.txt"
        try:
            entry = fetch.fetch_and_record(_url(yyyymm, name), NEW_DIR / name)
        except fetch.DatasetNotAvailableError:
            print(f"[versions] {name}: not available on the server (404)")
            contents[yyyymm] = None
            continue
        text = (config.REPO_ROOT / entry["destination"]).read_text(encoding="utf-8", errors="replace")
        contents[yyyymm] = text
        print(f"[versions] {name} ({entry['bytes']} bytes)")
        print(text.rstrip("\n"))
        print("[versions] ---")
    return contents


def fetch_2026_09(force=False):
    name = _raw_name(NEW_MONTH)
    try:
        entry = fetch.fetch_and_record(_url(NEW_MONTH, name), NEW_DIR / name, force=force)
    except fetch.DatasetNotAvailableError:
        print(f"[fetch202609] {name} is not on the server (404); the prelim file is not used")
        return None
    print(f"[fetch202609] {entry['destination']} {entry['bytes']} bytes skipped={entry['skipped']}")
    return config.REPO_ROOT / entry["destination"]


def _crop(ds):
    lat, lon, land, grid_mapping = _reference()
    selected = ds.sel(lat=lat, lon=lon, method="nearest")
    _require(
        selected["lat"].size == lat.size and np.allclose(selected["lat"].values, lat, atol=COORD_ATOL),
        "selected lat coordinates do not match the existing CA grid",
    )
    _require(
        selected["lon"].size == lon.size and np.allclose(selected["lon"].values, lon, atol=COORD_ATOL),
        "selected lon coordinates do not match the existing CA grid",
    )
    mask = xr.DataArray(land, coords={"lat": selected["lat"], "lon": selected["lon"]}, dims=("lat", "lon"))
    with xr.set_options(keep_attrs=True):
        selected = selected.where(mask)
    for v in VARS:
        _require(selected[v].dims == ("time", "lat", "lon"), f"{v} dims are {selected[v].dims}")
    if grid_mapping is not None:
        selected["spatial_ref"] = grid_mapping
        for v in VARS:
            selected[v].attrs["grid_mapping"] = "spatial_ref"
    return selected.load()


def _encoding(ds):
    return {
        v: {
            "zlib": True,
            "complevel": 4,
            "shuffle": True,
            "least_significant_digit": 2,
            "_FillValue": np.nan,
            "dtype": "float64",
        }
        for v in VARS
        if v in ds.data_vars
    }


def crop_to_ca(path, write=True, out_path=None):
    path = Path(path)
    with xr.open_dataset(path) as ds:
        cropped = _crop(ds)
    if not write:
        return cropped
    out_path = CA_OUT_DIR / f"ca-{path.name}" if out_path is None else Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    cropped.to_netcdf(tmp_path, encoding=_encoding(cropped))
    os.replace(tmp_path, out_path)
    return out_path


def describe_new_month(raw_path, ca_path):
    lat, lon, _, _ = _reference()
    with xr.open_dataset(raw_path) as raw, xr.open_dataset(ca_path) as ca:
        return {
            "raw_bytes": Path(raw_path).stat().st_size,
            "ca_bytes": Path(ca_path).stat().st_size,
            "n_days": int(raw.sizes["time"]),
            "time_exact": time_axis_exact(raw["time"].values, NEW_MONTH),
            "first_day": str(pd.Timestamp(raw["time"].values[0]).date()),
            "last_day": str(pd.Timestamp(raw["time"].values[-1]).date()),
            "grid_equal": bool(
                ca["lat"].size == lat.size
                and ca["lon"].size == lon.size
                and np.allclose(ca["lat"].values, lat, atol=COORD_ATOL)
                and np.allclose(ca["lon"].values, lon, atol=COORD_ATOL)
            ),
            "dims": tuple(ca["tmax"].dims),
            "nan_frac_tmax": float(ca["tmax"].isnull().values[:, _reference()[2]].mean()),
        }


def _in_revision_scope(yyyymm):
    year, month = int(yyyymm[:4]), int(yyyymm[4:])
    return (year in REVISION_YEARS and 6 <= month <= 9) or year == config.HOLDOUT_YEAR


def _compare_variable(current, local, name):
    common = np.intersect1d(current["time"].values, local["time"].values)
    cur = current[name].sel(time=common).values
    loc = local[name].sel(time=common).values
    nan_mismatch = int((np.isnan(cur) != np.isnan(loc)).sum())
    diff = np.abs(cur - loc)
    finite = np.isfinite(diff)
    max_diff = float(diff[finite].max()) if finite.any() else np.nan
    exceed = np.zeros(diff.shape, dtype=bool)
    exceed[finite] = diff[finite] > REVISION_THRESHOLD
    return {
        "max": max_diff,
        "n_cells": int(exceed.any(axis=0).sum()),
        "n_days": int(exceed.any(axis=(1, 2)).sum()),
        "n_cell_days": int(exceed.sum()),
        "nan_mismatch": nan_mismatch,
        "n_common_days": int(len(common)),
    }


def compare_revision(yyyymm, current, local):
    tmax = _compare_variable(current, local, "tmax")
    prcp = _compare_variable(current, local, "prcp")
    return {
        "yyyymm": yyyymm,
        "n_days_local": int(local.sizes["time"]),
        "n_days_current": int(current.sizes["time"]),
        "max_abs_diff_tmax": tmax["max"],
        "max_abs_diff_prcp": prcp["max"],
        "n_cells_gt_tmax": tmax["n_cells"],
        "n_days_gt_tmax": tmax["n_days"],
        "n_cell_days_gt_tmax": tmax["n_cell_days"],
        "n_cells_gt_prcp": prcp["n_cells"],
        "n_days_gt_prcp": prcp["n_days"],
        "n_cell_days_gt_prcp": prcp["n_cell_days"],
        "n_nan_mismatch": tmax["nan_mismatch"] + prcp["nan_mismatch"],
    }


def audit_revisions():
    if STALENESS_PATH.exists():
        staleness = pd.read_csv(STALENESS_PATH, dtype={"yyyymm": str})
    else:
        staleness = audit_staleness()
    flagged = flagged_months(staleness)
    in_scope = [m for m in flagged["yyyymm"] if _in_revision_scope(m)]
    print(f"[revisions] flagged months in scope (JJAS 2015-2025 or any 2026): {len(in_scope)}")
    if len(in_scope) > REVISION_MAX_MONTHS:
        print(f"[revisions] more than {REVISION_MAX_MONTHS} months; nothing downloaded")
        print(f"[revisions] months: {' '.join(in_scope)}")
        return None
    rows = []
    for yyyymm in in_scope:
        name = _raw_name(yyyymm)
        local_path = CA_DIR / _ca_name(yyyymm)
        try:
            entry = fetch.fetch_and_record(_url(yyyymm, name), CURRENT_DIR / name)
        except fetch.DatasetNotAvailableError:
            print(f"[revisions] {yyyymm}: server file missing (404)")
            continue
        current = crop_to_ca(config.REPO_ROOT / entry["destination"], write=False)
        with xr.open_dataset(local_path) as local:
            row = compare_revision(yyyymm, current, local.load())
        rows.append(row)
        print(
            f"[revisions] {yyyymm} max|d| tmax={row['max_abs_diff_tmax']:.4f} prcp={row['max_abs_diff_prcp']:.4f} "
            f"cell-days>{REVISION_THRESHOLD} tmax={row['n_cell_days_gt_tmax']} prcp={row['n_cell_days_gt_prcp']}"
        )
    df = pd.DataFrame(rows)
    atomic.write_csv(df, REVISIONS_PATH, index=False)
    return df
