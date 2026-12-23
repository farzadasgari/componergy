import functools
import hashlib
import os
from pathlib import Path

import numpy as np
import xarray as xr

from componergy.daily import config
from componergy.daily.data import climate_daily

REPLACED_MONTHS = ("2023-07", "2026-05", "2026-06", "2026-07", "2026-08")
NEW_CROP_MONTH = "2026-09"
SOURCE_LABELS = ("local_crop", "current_raw", "new_crop")
PROBE_MONTHS = ((1951, 1), (2023, 7), (2025, 12), (2026, 9))
MM_UNITS = ("millimeter", "millimeters", "millimetre", "millimetres", "mm", "mm/day")
CLIMATOLOGY_PATH = config.DATA_PROCESSED / "prcp_climatology_1951_2025.nc"


class ClimatologyError(Exception):
    pass


def _key(year, month):
    return f"{int(year):04d}-{int(month):02d}"


def source_for(year, month):
    key = _key(year, month)
    yyyymm = key.replace("-", "")
    if key in REPLACED_MONTHS:
        return Path(climate_daily.CURRENT_DIR) / climate_daily._raw_name(yyyymm), "current_raw"
    if key == NEW_CROP_MONTH:
        return Path(climate_daily.CA_OUT_DIR) / climate_daily._ca_name(yyyymm), "new_crop"
    return Path(climate_daily.CA_DIR) / climate_daily._ca_name(yyyymm), "local_crop"


def baseline_months():
    return [
        (year, month)
        for year in range(config.BASELINE_START_YEAR, config.BASELINE_END_YEAR + 1)
        for month in range(1, 13)
    ]


@functools.lru_cache(maxsize=8)
def _axes_of(path):
    with xr.open_dataset(path) as ds:
        return ds["lat"].values.copy(), ds["lon"].values.copy()


def grid_axes():
    path, _ = source_for(*baseline_months()[0])
    lat, lon = _axes_of(str(path))
    return lat.copy(), lon.copy()


def open_month(year, month, var="prcp"):
    path, label = source_for(year, month)
    if not path.exists():
        raise FileNotFoundError(str(path))
    yyyymm = _key(year, month).replace("-", "")
    with xr.open_dataset(path) as ds:
        if label == "current_raw":
            cropped = climate_daily._crop(ds)
            data = cropped[var]
        else:
            data = ds[var].load()
    lat, lon = grid_axes()
    if not (np.array_equal(data["lat"].values, lat) and np.array_equal(data["lon"].values, lon)):
        raise ValueError(f"{path.name}: lat/lon are not exactly equal to the 1951-01 CA crop axes")
    if not climate_daily.time_axis_exact(data["time"].values, yyyymm):
        raise ValueError(f"{path.name}: time axis is not the exact calendar month")
    return data.transpose("time", "lat", "lon")


def land_mask_from(data):
    return np.isfinite(data.isel(time=0).values)


def probe_land_masks(months=PROBE_MONTHS):
    masks = {}
    for year, month in months:
        data = open_month(year, month, "prcp")
        land = land_mask_from(data)
        finite = np.isfinite(data.values)
        if not (finite == land[None]).all():
            raise ClimatologyError(f"{_key(year, month)}: finite pattern changes between days")
        masks[_key(year, month)] = land
    reference_key = _key(*months[0])
    differing = [k for k, m in masks.items() if not np.array_equal(m, masks[reference_key])]
    counts = {k: int(m.sum()) for k, m in masks.items()}
    return masks[reference_key], counts, differing


def _relative(path):
    path = Path(path).resolve()
    try:
        return path.relative_to(config.REPO_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def sources_digest(months=None):
    months = baseline_months() if months is None else months
    lines = []
    counts = {label: 0 for label in SOURCE_LABELS}
    for year, month in months:
        path, label = source_for(year, month)
        counts[label] += 1
        stat = path.stat()
        lines.append(f"{label}|{_relative(path)}|{stat.st_size}|{stat.st_mtime_ns}")
    digest = hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()
    return digest, counts


def accumulate_climatology(months, land, report_every=100):
    total = np.zeros(land.shape, dtype="float64")
    n_days = 0
    units = set()
    for index, (year, month) in enumerate(months):
        data = open_month(year, month, "prcp")
        units.add(str(data.attrs.get("units")))
        values = data.values
        finite = np.isfinite(values)
        if not finite[:, land].all():
            raise ClimatologyError(f"NaN on a land cell in {_key(year, month)}")
        if finite[:, ~land].any():
            raise ClimatologyError(f"finite value off the land mask in {_key(year, month)}")
        total += np.where(land[None], values, 0.0).sum(axis=0, dtype="float64")
        n_days += values.shape[0]
        if report_every and (index + 1) % report_every == 0:
            print(f"[climatology] {index + 1}/{len(months)} months")
    if len(units) != 1 or next(iter(units)) not in MM_UNITS:
        raise ClimatologyError(f"unexpected precipitation units: {sorted(units)}")
    return total, n_days, next(iter(units))


def _write_cache(path, total, clim, land, attrs, lat, lon):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ds = xr.Dataset(
        {
            "prcp_sum": (("lat", "lon"), total),
            "prcp_clim": (("lat", "lon"), np.where(land, clim, np.nan)),
            "land_mask": (("lat", "lon"), land.astype("int8")),
        },
        coords={"lat": lat, "lon": lon},
        attrs=attrs,
    )
    tmp = path.with_name(path.name + ".tmp")
    ds.to_netcdf(tmp)
    os.replace(tmp, path)


def load_or_compute_climatology(land, force=False, path=None, months=None):
    path = Path(CLIMATOLOGY_PATH if path is None else path)
    months = baseline_months() if months is None else months
    digest, counts = sources_digest(months)
    lat, lon = grid_axes()
    if path.exists() and not force:
        with xr.open_dataset(path) as ds:
            attrs = dict(ds.attrs)
            cached_land = ds["land_mask"].values.astype(bool)
            clim = ds["prcp_clim"].values.copy()
            total = ds["prcp_sum"].values.copy()
        if (
            attrs.get("sources_digest") == digest
            and int(attrs.get("n_months", -1)) == len(months)
            and np.array_equal(cached_land, land)
        ):
            return {
                "clim": clim,
                "sum": total,
                "n_days": int(attrs["n_days"]),
                "n_months": int(attrs["n_months"]),
                "units": str(attrs["units"]),
                "counts": counts,
                "digest": digest,
                "reused": True,
            }
    total, n_days, units = accumulate_climatology(months, land)
    clim = np.where(land, total / n_days, np.nan)
    attrs = {
        "description": "mean daily precipitation per cell over all days of the baseline months",
        "units": units,
        "n_months": len(months),
        "n_days": n_days,
        "sources_digest": digest,
        "land_nan_days": 0,
        **{f"count_{label}": counts[label] for label in SOURCE_LABELS},
    }
    _write_cache(path, total, clim, land, attrs, lat, lon)
    return {
        "clim": clim,
        "sum": total,
        "n_days": n_days,
        "n_months": len(months),
        "units": units,
        "counts": counts,
        "digest": digest,
        "reused": False,
    }
