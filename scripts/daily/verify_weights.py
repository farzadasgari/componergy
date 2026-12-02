import datetime
import hashlib
import importlib.metadata
import json
import os
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
import xarray as xr
from pyproj import Geod
from scipy.spatial import cKDTree
from shapely.geometry import Point

from componergy.daily import config
from componergy.daily.data.weights import weighted_mean

WEIGHTS = config.DATA_PROCESSED / "weights_ca.nc"
CA_DIR = config.REPO_ROOT / "data" / "intermediate" / "nclimgrid-ca"
NEW_CA = config.DATA_INTERMEDIATE / "climate_ca" / "ca-ncdd-202609-grd-scaled.nc"
CURRENT_DIR = config.DATA_RAW / "climate_current"
CENSUS = config.DATA_RAW / "census" / "CenPop2020_Mean_BG06.txt"
COUNTY_ZIP = config.DATA_RAW / "census" / "cb_2020_us_county_500k.zip"
MASK = config.DATA_INTERMEDIATE / "huc4_ca_mask.geojson"
WORKBOOK = config.REPO_ROOT / "data" / "raw" / "electricity" / "county_electricity_consumption_2008-2024.xlsx"
RW3_TABLE = config.OUT_TABLES / "rw3_counties.csv"
OUT_CSV = config.OUT_TABLES / "weights_verification.csv"
OUT_JSON = config.OUT_LOGS / "s1d_verify.json"
MAPS = ("W_H", "W_D", "RW1", "RW2", "RW3")
SEED = 42

ROWS = []


def rec(check, item, status, value, tolerance=""):
    ROWS.append({"check": check, "item": item, "status": status, "value": value, "tolerance": tolerance})
    print(f"[{check}] {status} {item}: {value}" + (f" (tol {tolerance})" if tolerance != "" else ""))


def judge(check, item, value, tolerance):
    rec(check, item, "PASS" if value <= tolerance else "FAIL", float(value), tolerance)


def atomic_write(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        handle.write(text)
    os.replace(tmp, path)


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ca_path(year, month):
    return CA_DIR / f"ca-ncdd-{year}{month:02d}-grd-scaled.nc"


def edges(c):
    c = np.asarray(c, dtype="float64")
    e = np.empty(c.size + 1)
    e[1:-1] = (c[:-1] + c[1:]) / 2
    e[0] = c[0] - (c[1] - c[0]) / 2
    e[-1] = c[-1] + (c[-1] - c[-2]) / 2
    return e


def unit_xyz(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])


def v1(ds):
    lat = ds["lat"].values
    lon = ds["lon"].values
    with xr.open_dataset(ca_path(1951, 1)) as ref:
        ref_lat, ref_lon = ref["lat"].values.copy(), ref["lon"].values.copy()
        tmax0 = ref["tmax"].isel(time=0).values.copy()
    land = np.isfinite(tmax0)
    rec("V1", "land_mask identical to finite Tmax day 1 of 1951-01", "PASS" if np.array_equal(land, ds["land_mask"].values.astype(bool)) else "FAIL", int((land != ds["land_mask"].values.astype(bool)).sum()), 0)
    rec("V1", "dtypes saved lat/lon vs 1951-01 crop", "FINDING", f"{lat.dtype}/{lon.dtype} vs {ref_lat.dtype}/{ref_lon.dtype}")
    rec("V1", "saved lat/lon exactly equal to 1951-01 crop", "PASS" if np.array_equal(lat, ref_lat) and np.array_equal(lon, ref_lon) else "FAIL", "")
    with xr.open_dataset(NEW_CA) as new:
        same = np.array_equal(new["lat"].values, lat) and np.array_equal(new["lon"].values, lon)
        rec("V1", "2026-09 climate_ca coordinates exactly equal", "PASS" if same else "FAIL", f"dtype {new['lat'].dtype}")
    for path in sorted(CURRENT_DIR.glob("ncdd-*-grd-scaled.nc")):
        with xr.open_dataset(path) as cur:
            if cur["lat"].size == lat.size and cur["lon"].size == lon.size:
                same = np.array_equal(cur["lat"].values, lat) and np.array_equal(cur["lon"].values, lon)
                rec("V1", f"{path.name} on CA grid, coordinates exactly equal", "PASS" if same else "FAIL", f"dtype {cur['lat'].dtype}")
            else:
                sub_lat = cur["lat"].values[(cur["lat"].values >= lat.min()) & (cur["lat"].values <= lat.max())]
                sub_lon = cur["lon"].values[(cur["lon"].values >= lon.min()) & (cur["lon"].values <= lon.max())]
                same = np.array_equal(sub_lat, lat) and np.array_equal(sub_lon, lon)
                rec(
                    "V1",
                    f"{path.name} full grid {cur['prcp'].shape[1:]}; bbox-cropped axes exactly equal",
                    "PASS" if same else "FINDING",
                    f"cropped {sub_lat.size}x{sub_lon.size} dtype {cur['lat'].dtype}",
                )
    return land


def v2(ds, land):
    lat = ds["lat"].values.astype("float64")
    lon = ds["lon"].values.astype("float64")
    df = pd.read_csv(CENSUS, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    pop = df["POPULATION"].to_numpy(dtype="float64")
    li, lj = np.nonzero(land)
    tree = cKDTree(unit_xyz(lat[li], lon[lj]))
    _, nearest = tree.query(unit_xyz(df["LATITUDE"].to_numpy(), df["LONGITUDE"].to_numpy()))
    flat = li[nearest] * lon.size + lj[nearest]
    cell_pop = np.bincount(flat, weights=pop, minlength=land.size).reshape(land.shape)
    mine = cell_pop / cell_pop.sum()
    saved = ds["W_H"].values
    rec("V2", "block groups / population", "FINDING", f"{len(df)} / {int(pop.sum())}")
    saved_pop = saved * pop.sum()
    differing_cells = np.abs(cell_pop - saved_pop) > 0.5
    differing_bg = int(differing_cells.ravel()[flat].sum())
    moved = 0.5 * float(np.abs(cell_pop - saved_pop).sum())
    rec("V2", "block groups in cells whose population differs from saved W_H (proxy for differing assignments)", "FINDING" if differing_bg else "PASS", differing_bg)
    rec("V2", "population in differing assignments (half the L1 of cell populations)", "FINDING" if moved else "PASS", moved)
    judge("V2", "L1 distance W_H", np.abs(mine - saved).sum(), 0.01)
    rec("V2", "max single-cell difference", "FINDING", float(np.abs(mine - saved).max()))
    rec("V2", "cells with positive weight (mine / saved)", "FINDING", f"{int((mine > 0).sum())} / {int((saved > 0).sum())}")
    for name in MAPS:
        rec("V2", f"cells with positive weight in saved {name}", "FINDING", int((ds[name].values > 0).sum()))


def v3(ds, land):
    lat = ds["lat"].values.astype("float64")
    lon = ds["lon"].values.astype("float64")
    total = np.zeros(land.shape)
    days = 0
    mean_of_means = np.zeros(land.shape)
    n_months = 0
    for year in range(1951, 2026):
        for month in range(1, 13):
            if (year, month) == (2023, 7):
                continue
            with xr.open_dataset(ca_path(year, month)) as m:
                values = m["prcp"].values
            total += np.where(land[None], values, 0.0).sum(axis=0)
            mean_of_means += np.where(land, values.mean(axis=0), 0.0)
            days += values.shape[0]
            n_months += 1
    clim = np.where(land, total / days, np.nan)
    clim2 = np.where(land, mean_of_means / n_months, np.nan)
    rec("V3a", "local months / days used", "FINDING", f"{n_months} / {days}")
    saved = ds["prcp_clim_mm_day"].values
    rel = np.abs(clim[land] - saved[land]) / saved[land]
    rec("V3a", "max relative difference to saved climatology (all days)", "FINDING", float(rel.max()))
    rec("V3a", "mean relative difference", "FINDING", float(rel.mean()))
    rel2 = np.abs(clim2[land] - saved[land]) / saved[land]
    rec("V3a", "max relative difference, mean of monthly means", "FINDING", float(rel2.max()))
    huc = ds["huc_mask"].values.astype(bool)
    wd = np.where(huc & land, clim, 0.0)
    wd = wd / wd.sum()
    rw1 = np.where(land, clim, 0.0)
    rw1 = rw1 / rw1.sum()
    judge("V3b", "L1 distance W_D", np.abs(wd - ds["W_D"].values).sum(), 0.005)
    judge("V3b", "L1 distance RW1", np.abs(rw1 - ds["RW1"].values).sum(), 0.005)
    gdf = gpd.read_file(MASK)
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    gdf = gdf.to_crs("EPSG:4326")
    union = gdf.geometry.union_all()
    lat_grid, lon_grid = np.meshgrid(lat, lon, indexing="ij")
    cl, co = lat_grid[land], lon_grid[land]
    near = shapely.distance(union.boundary, shapely.points(co, cl)) <= 0.1
    rng = np.random.default_rng(SEED)
    pick = rng.choice(cl.size, size=2000, replace=False)
    chosen = np.zeros(cl.size, dtype=bool)
    chosen[pick] = True
    chosen |= near
    idx = np.flatnonzero(chosen)
    saved_flat = huc[land]
    disagree = 0
    for i in idx:
        if Point(co[i], cl[i]).within(union) != saved_flat[i]:
            disagree += 1
    rec("V3c", f"tested cells ({int(near.sum())} near boundary + 2000 random), disagreements with saved huc_mask", "PASS" if disagree == 0 else "FAIL", disagree, 0)
    wd_saved = ds["W_D"].values
    rec("V3d", "saved W_D support cells", "FINDING", int((wd_saved > 0).sum()))
    if "huc4" in gdf.columns:
        for _, feature in gdf.iterrows():
            inside = shapely.contains_xy(feature.geometry, lon_grid, lat_grid) & land
            rec("V3d", f"huc4 {feature['huc4']}: cells / W_D share", "FINDING", f"{int(inside.sum())} / {float(wd_saved[inside].sum()):.6f}")
    else:
        rec("V3d", "mask file has no huc4 column", "FINDING", "")
    return clim


def v4_v5(ds, land):
    lat = ds["lat"].values.astype("float64")
    lon = ds["lon"].values.astype("float64")
    le, oe = edges(lat), edges(lon)
    geod = Geod(ellps="WGS84")
    area = np.zeros(land.shape)
    for i, j in zip(*np.nonzero(land)):
        lons = [oe[j], oe[j + 1], oe[j + 1], oe[j]]
        lats = [le[i], le[i], le[i + 1], le[i + 1]]
        area[i, j] = abs(geod.polygon_area_perimeter(lons, lats)[0]) / 1e6
    mine = area / area.sum()
    saved = ds["RW2"].values
    rel = np.abs(mine[land] - saved[land]) / saved[land]
    rec("V4", "max relative difference RW2", "FINDING", float(rel.max()))
    judge("V4", "L1 distance RW2", np.abs(mine - saved).sum(), 0.01)
    ratio = float(np.nansum(ds["cell_area_km2"].values[land]) / area.sum())
    rec("V5", "saved spherical land area / geodesic land area", "PASS" if abs(ratio - 1) <= 0.005 else "FAIL", ratio, 0.005)


def v6(ds, land):
    lat = ds["lat"].values.astype("float64")
    lon = ds["lon"].values.astype("float64")
    wb = pd.read_excel(WORKBOOK, header=1)
    wb = wb[(wb["Year"] >= 2015) & (wb["Year"] <= 2024)]
    annual = wb.groupby([wb["CountyName"].str.strip().str.casefold(), "Year"])["Consumption (MWh)"].sum()
    mean_annual = annual.groupby(level=0).mean()
    share = mean_annual / mean_annual.sum()
    table = pd.read_csv(RW3_TABLE, dtype={"county_fips": str})
    table["key"] = table["county_name"].str.strip().str.casefold()
    joined = table.set_index("key")["share"].reindex(share.index)
    if joined.isna().any():
        rec("V6a", "workbook counties missing from rw3_counties.csv", "FAIL", int(joined.isna().sum()), 0)
    judge("V6a", "max abs difference of county share", float((joined - share).abs().max()), 1e-9)
    counties = gpd.read_file(f"zip://{COUNTY_ZIP}")
    counties = counties[counties["STATEFP"] == "06"].set_crs("EPSG:4326", allow_override=True)
    counties = counties.assign(key=counties["NAME"].str.strip().str.casefold()).reset_index(drop=True)
    rec("V6b", "California counties in polygon file", "FINDING", len(counties))
    lat_grid, lon_grid = np.meshgrid(lat, lon, indexing="ij")
    pts = gpd.GeoDataFrame({"cell": np.flatnonzero(land.ravel())}, geometry=gpd.points_from_xy(lon_grid[land], lat_grid[land]), crs="EPSG:4326")
    joined_pts = gpd.sjoin(pts, counties[["key", "geometry"]], how="left", predicate="within")
    joined_pts = joined_pts[~joined_pts.index.duplicated(keep="first")]
    unassigned = int(joined_pts["key"].isna().sum())
    rec("V6b", "land cells whose center falls in no county", "FINDING", unassigned)
    area = ds["cell_area_km2"].values.ravel()
    rebuilt = np.zeros(land.size)
    errors = []
    for key, group in joined_pts.dropna(subset=["key"]).groupby("key"):
        cells = group["cell"].to_numpy()
        rebuilt[cells] = share[key] * area[cells] / area[cells].sum()
        errors.append(abs(ds["RW3"].values.ravel()[cells].sum() - share[key]))
    saved = ds["RW3"].values.ravel()
    l1 = float(np.abs(rebuilt - saved).sum())
    status = "PASS" if l1 <= 0.01 else "FAIL"
    rec("V6c", "L1 distance RW3", status, l1, 0.01)
    if unassigned:
        rec("V6c", "share of saved RW3 sitting on cells with no county in my join", "FINDING", float(saved[joined_pts[joined_pts["key"].isna()]["cell"].to_numpy()].sum()))
    judge("V6d", "max abs error of saved RW3 sum per county vs share", max(errors), 1e-9)
    no_cells = sorted(set(share.index) - set(joined_pts["key"].dropna()))
    rec("V6d", "counties with no cell center", "FINDING", len(no_cells))


def v7(ds, land):
    lat_c, lon_c = ds["lat"], ds["lon"]
    rng = np.random.default_rng(SEED)
    values = rng.standard_normal((5, land.shape[0], land.shape[1])).astype("float32")
    values[:, ~land] = np.nan
    field = xr.DataArray(values, dims=("time", "lat", "lon"), coords={"time": np.arange(5), "lat": lat_c, "lon": lon_c})
    worst_a = worst_b = worst_2d = 0.0
    for name in MAPS:
        w = ds[name].values
        ref = np.einsum("tij,ij->t", np.nan_to_num(values.astype("float64")), w)
        got = weighted_mean(field, name).values
        worst_a = max(worst_a, float(np.abs(got - ref).max()))
        moved = field.transpose("lat", "lon", "time")
        got_b = weighted_mean(moved, name)
        worst_b = max(worst_b, float(np.abs(got_b.transpose("time").values - ref).max()))
        got_2d = float(weighted_mean(field.isel(time=0), name))
        worst_2d = max(worst_2d, abs(got_2d - ref[0]))
    judge("V7a", "max abs difference, dims (time, lat, lon)", worst_a, 1e-9)
    judge("V7b", "max abs difference, dims (lat, lon, time)", worst_b, 1e-9)
    judge("V7b", "max abs difference, single 2D field", worst_2d, 1e-9)
    w_d = ds["W_D"].values
    zero_cell = tuple(np.argwhere(land & (w_d == 0))[0])
    f_zero = field.copy(deep=True)
    f_zero.values[(slice(None), *zero_cell)] = np.nan
    try:
        weighted_mean(f_zero, "W_D")
        ok = True
    except Exception as exc:
        ok = False
        detail = repr(exc)
    rec("V7c", "NaN on a zero-weight cell does not raise", "PASS" if ok else "FAIL", "" if ok else detail)
    support_cell = tuple(np.argwhere(w_d > 0)[0])
    f_bad = field.copy(deep=True)
    f_bad.values[(slice(None), *support_cell)] = np.nan
    try:
        weighted_mean(f_bad, "W_D")
        raised = False
    except ValueError:
        raised = True
    rec("V7c", "NaN inside the support raises ValueError", "PASS" if raised else "FAIL", "")
    land_ref = land
    days = []
    with xr.open_dataset(ca_path(1951, 1)) as a:
        days.append(("1951-01 day 1", a[["tmax", "prcp"]].isel(time=0).load()))
    with xr.open_dataset(CURRENT_DIR / "ncdd-202307-grd-scaled.nc") as b:
        sub = b[["tmax", "prcp"]].sel(lat=lat_c.values, lon=lon_c.values, method="nearest").isel(time=0).load()
        exact = np.array_equal(sub["lat"].values, lat_c.values) and np.array_equal(sub["lon"].values, lon_c.values)
        rec("V7d", "2023-07 own crop coordinates exactly equal to saved grid", "PASS" if exact else "FAIL", "")
        sub = sub.where(xr.DataArray(land_ref, dims=("lat", "lon"), coords={"lat": sub["lat"], "lon": sub["lon"]}))
        days.append(("2023-07 day 1", sub))
    with xr.open_dataset(NEW_CA) as c:
        days.append(("2026-09 day 1", c[["tmax", "prcp"]].isel(time=0).load()))
    for label, day in days:
        for var in ("tmax", "prcp"):
            field2 = day[var]
            if not (np.array_equal(field2["lat"].values, lat_c.values) and np.array_equal(field2["lon"].values, lon_c.values)):
                rec("V7d", f"{label} {var} coordinates differ from saved grid", "FAIL", "")
                continue
            arr = np.nan_to_num(field2.values.astype("float64"))
            for name in ("W_H", "W_D"):
                got = float(weighted_mean(field2, name))
                ref = float(np.einsum("ij,ij->", arr, ds[name].values))
                status = "PASS" if abs(got - ref) <= 1e-9 else "FAIL"
                extra = f" value {got:.6f}" if (name == "W_H" and var == "tmax") else ""
                rec("V7d", f"{label} {var} {name}", status, f"diff {abs(got - ref):.3e}{extra}", 1e-9)


def main():
    with xr.open_dataset(WEIGHTS) as handle:
        ds = handle.load()
    land = v1(ds)
    v2(ds, land)
    v3(ds, land)
    v4_v5(ds, land)
    v6(ds, land)
    v7(ds, land)
    frame = pd.DataFrame(ROWS)
    config.OUT_TABLES.mkdir(parents=True, exist_ok=True)
    tmp = OUT_CSV.with_name(OUT_CSV.name + ".tmp")
    frame.to_csv(tmp, index=False)
    os.replace(tmp, OUT_CSV)
    inputs = [WEIGHTS, CENSUS, MASK, COUNTY_ZIP, WORKBOOK, RW3_TABLE, ca_path(1951, 1), NEW_CA, *sorted(CURRENT_DIR.glob("ncdd-*-grd-scaled.nc"))]
    libs = {}
    for name in ("numpy", "pandas", "xarray", "geopandas", "shapely", "pyproj", "scipy", "netCDF4", "openpyxl"):
        libs[name] = importlib.metadata.version(name)
    log = {
        "run_timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "python": sys.version,
        "libraries": libs,
        "input_sha256": {str(Path(p).relative_to(config.REPO_ROOT)): sha256_of(p) for p in inputs},
        "note": "the 899 local baseline crop files are read but not hashed individually",
        "results": ROWS,
    }
    atomic_write(OUT_JSON, json.dumps(log, indent=2, default=str) + "\n")
    counts = frame["status"].value_counts().to_dict()
    print(f"[summary] {counts}")


if __name__ == "__main__":
    main()
