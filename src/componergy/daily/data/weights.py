import datetime
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapely
import xarray as xr
from matplotlib.colors import LogNorm

from componergy.daily import config
from componergy.daily.data import atomic, climate_source, counties, population, wbd

R_KM = 6371.0088
MAPS = ("W_H", "W_D", "RW1", "RW2", "RW3")
WEIGHTS_PATH = config.DATA_PROCESSED / "weights_ca.nc"
SANITY_PATH = config.OUT_TABLES / "weights_sanity.csv"
OVERLAP_PATH = config.OUT_TABLES / "weights_overlap.csv"
REPORT_PATH = config.OUT_TABLES / "weights_report.csv"
RW3_COUNTIES_PATH = config.OUT_TABLES / "rw3_counties.csv"
FIGURE_PATH = config.OUT_FIGURES / "weights_maps.png"
LOG_PATH = config.OUT_LOGS / "s1d_weights.json"

CA_BLOCK_GROUPS = 25607
CA_POPULATION = 39538223
CA_ZERO_POPULATION = 50
DAYS_PER_YEAR = 365.25
CELL_WIDTH_DEG = 1.0 / 24.0
CHUNK_DAYS = 31
AREA_RATIO_RANGE = (0.90, 1.10)
PRECIP_RANGE_MM = (300.0, 900.0)

DESCRIPTIONS = {
    "W_H": "heat weights: 2020 Census block-group population-weighted centroids assigned to the nearest California land cell, fixed in time",
    "W_D": "dryness weights (primary): climatological mean precipitation 1951-2025 over cells inside the HUC4 mask 1802-1804 clipped to California",
    "RW1": "precipitation-weighted statewide: climatological mean precipitation over all California land cells",
    "RW2": "area-weighted statewide: spherical cell area over all California land cells",
    "RW3": "CEC county consumption share (mean annual 2015-2024) spread over county land cells in proportion to cell area",
}


class GuardError(Exception):
    pass


def cell_edges(centers):
    c = np.asarray(centers, dtype="float64")
    if c.size < 2:
        raise ValueError("an axis needs at least two centers")
    edges = np.empty(c.size + 1, dtype="float64")
    edges[1:-1] = (c[:-1] + c[1:]) / 2.0
    edges[0] = c[0] - (c[1] - c[0]) / 2.0
    edges[-1] = c[-1] + (c[-1] - c[-2]) / 2.0
    return edges


def cell_areas_km2(lat, lon):
    lat_edges = cell_edges(lat)
    lon_edges = cell_edges(lon)
    d_sin = np.abs(np.sin(np.radians(lat_edges[1:])) - np.sin(np.radians(lat_edges[:-1])))
    d_lon = np.abs(np.radians(lon_edges[1:] - lon_edges[:-1]))
    return R_KM**2 * d_sin[:, None] * d_lon[None, :]


def nearest_axis_index(values, axis):
    values = np.asarray(values, dtype="float64")
    axis = np.asarray(axis, dtype="float64")
    return np.abs(values[:, None] - axis[None, :]).argmin(axis=1)


def assert_in_bbox(lat_points, lon_points, lat, lon):
    lat_edges = cell_edges(lat)
    lon_edges = cell_edges(lon)
    outside = (
        (lat_points < lat_edges.min())
        | (lat_points > lat_edges.max())
        | (lon_points < lon_edges.min())
        | (lon_points > lon_edges.max())
    )
    if outside.any():
        raise ValueError(f"{int(outside.sum())} centroids lie outside the grid bounding box")


def assign_to_cells(lat_points, lon_points, lat, lon, land, chunk=200):
    lat_points = np.asarray(lat_points, dtype="float64")
    lon_points = np.asarray(lon_points, dtype="float64")
    lat = np.asarray(lat, dtype="float64")
    lon = np.asarray(lon, dtype="float64")
    free = nearest_axis_index(lat_points, lat) * lon.size + nearest_axis_index(lon_points, lon)
    land_flat = land.ravel()
    flat = free.copy()
    reassigned = ~land_flat[free]
    if reassigned.any():
        land_index = np.flatnonzero(land_flat)
        lat_grid, lon_grid = np.meshgrid(lat, lon, indexing="ij")
        land_lat = lat_grid.ravel()[land_index]
        land_lon = lon_grid.ravel()[land_index]
        todo = np.flatnonzero(reassigned)
        for start in range(0, todo.size, chunk):
            part = todo[start : start + chunk]
            d2 = (lat_points[part, None] - land_lat[None, :]) ** 2 + (lon_points[part, None] - land_lon[None, :]) ** 2
            flat[part] = land_index[d2.argmin(axis=1)]
    return flat, free, reassigned


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = p2 - p1
    dlmb = np.radians(lon2) - np.radians(lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlmb / 2) ** 2
    return 2 * R_KM * np.arcsin(np.sqrt(a))


def build_w_h(lat_points, lon_points, pop, lat, lon, land):
    lat_points = np.asarray(lat_points, dtype="float64")
    lon_points = np.asarray(lon_points, dtype="float64")
    pop = np.asarray(pop, dtype="float64")
    assert_in_bbox(lat_points, lon_points, lat, lon)
    flat, _, reassigned = assign_to_cells(lat_points, lon_points, lat, lon, land)
    cell_pop = np.bincount(flat, weights=pop, minlength=land.size)
    total = cell_pop.sum()
    weights = (cell_pop / total).reshape(land.shape)
    n_lon = len(lon)
    cell_lat = np.asarray(lat, dtype="float64")[flat // n_lon]
    cell_lon = np.asarray(lon, dtype="float64")[flat % n_lon]
    km = haversine_km(lat_points, lon_points, cell_lat, cell_lon)
    deg = np.hypot(lat_points - cell_lat, lon_points - cell_lon)
    far = deg > CELL_WIDTH_DEG
    stats = {
        "n_block_groups": int(pop.size),
        "n_zero_pop": int((pop == 0).sum()),
        "total_population_assigned": float(total),
        "n_reassigned_not_land": int(reassigned.sum()),
        "pop_reassigned_not_land": float(pop[reassigned].sum()),
        "max_distance_km": float(km.max()),
        "mean_distance_km_pop_weighted": float((km * pop).sum() / total),
        "n_farther_than_one_cell_width": int(far.sum()),
        "pop_farther_than_one_cell_width": float(pop[far].sum()),
        "n_cells_positive": int((weights > 0).sum()),
    }
    return weights, stats


def inside_polygons(geometry, lat, lon):
    lat_grid, lon_grid = np.meshgrid(np.asarray(lat, dtype="float64"), np.asarray(lon, dtype="float64"), indexing="ij")
    return shapely.contains_xy(geometry, lon_grid, lat_grid)


def build_w_d(clim, land, inside):
    support = np.asarray(inside, dtype=bool) & land
    if not support.any():
        raise ValueError("no land cell inside the mask")
    values = clim[support]
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("climatology inside the mask must be finite and strictly positive")
    weights = np.zeros(land.shape, dtype="float64")
    weights[support] = values / values.sum()
    return weights


def build_rw1(clim, land):
    values = clim[land]
    if not np.isfinite(values).all() or (values < 0).any() or values.sum() <= 0:
        raise ValueError("climatology on land must be finite, nonnegative and not all zero")
    weights = np.zeros(land.shape, dtype="float64")
    weights[land] = values / values.sum()
    return weights


def build_rw2(area, land):
    weights = np.zeros(land.shape, dtype="float64")
    weights[land] = area[land] / area[land].sum()
    return weights


def sanity_table(maps, lat, lon):
    lat_grid, lon_grid = np.meshgrid(np.asarray(lat, dtype="float64"), np.asarray(lon, dtype="float64"), indexing="ij")
    rows = []
    for name in MAPS:
        w = maps[name]
        positive = w > 0
        flat = w.ravel()
        index = int(flat.argmax())
        rows.append(
            {
                "map": name,
                "n_cells_positive": int(positive.sum()),
                "sum": float(w.sum()),
                "min_positive": float(w[positive].min()),
                "max": float(flat[index]),
                "max_cell_lat": float(lat_grid.ravel()[index]),
                "max_cell_lon": float(lon_grid.ravel()[index]),
                "effective_n": float(1.0 / (w**2).sum()),
                "top10_share": float(np.sort(flat)[-10:].sum()),
                "centroid_lat": float((w * lat_grid).sum() / w.sum()),
                "centroid_lon": float((w * lon_grid).sum() / w.sum()),
            }
        )
    return pd.DataFrame(rows)


def overlap_table(maps):
    matrix = np.array([[np.minimum(maps[a], maps[b]).sum() for b in MAPS] for a in MAPS])
    return pd.DataFrame(matrix, index=list(MAPS), columns=list(MAPS))


def save_weights(path, lat, lon, arrays, attrs):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    variables = {}
    for name, values in arrays.items():
        values = np.asarray(values)
        entry = (("lat", "lon"), values)
        if name in DESCRIPTIONS:
            entry = (("lat", "lon"), values, {"description": DESCRIPTIONS[name]})
        variables[name] = entry
    ds = xr.Dataset(variables, coords={"lat": lat, "lon": lon}, attrs=attrs)
    encoding = {name: {"zlib": True, "complevel": 4} for name in arrays}
    tmp = path.with_name(path.name + ".tmp")
    ds.to_netcdf(tmp, encoding=encoding)
    os.replace(tmp, path)


def load_weights(path=None):
    path = WEIGHTS_PATH if path is None else Path(path)
    with xr.open_dataset(path) as ds:
        return ds.load()


def weighted_mean(field, name, weights=None):
    if weights is None:
        weights = load_weights()
    if "lat" not in field.dims or "lon" not in field.dims:
        raise ValueError("field must have lat and lon dimensions")
    if not (
        np.array_equal(field["lat"].values, weights["lat"].values)
        and np.array_equal(field["lon"].values, weights["lon"].values)
    ):
        raise ValueError("field coordinates are not exactly equal to the weights grid")
    lead = [d for d in field.dims if d not in ("lat", "lon")]
    ordered = field.transpose(*lead, "lat", "lon")
    w = weights[name].values
    support = w > 0
    data = ordered.values
    flat = data.reshape((int(np.prod(data.shape[:-2])), *data.shape[-2:]))
    result = np.empty(flat.shape[0], dtype="float64")
    for start in range(0, flat.shape[0], CHUNK_DAYS):
        values = flat[start : start + CHUNK_DAYS][:, support].astype("float64")
        if np.isnan(values).any():
            raise ValueError(f"NaN inside the support of {name}")
        result[start : start + CHUNK_DAYS] = values @ w[support]
    result = result.reshape(data.shape[:-2])
    coords = {d: ordered.coords[d] for d in lead if d in ordered.coords}
    return xr.DataArray(result, dims=lead, coords=coords)


def save_figure(maps, lat, lon, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    base = plt.get_cmap("viridis")
    cmap = base.with_extremes(under=base(0.0))
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    flat_axes = axes.ravel()
    aspect = 1.0 / np.cos(np.radians(float(np.mean(lat))))
    for ax, name in zip(flat_axes, MAPS):
        w = maps[name]
        vmax = float(w.max())
        masked = np.ma.masked_less_equal(w, 0.0)
        mesh = ax.pcolormesh(lon, lat, masked, norm=LogNorm(vmin=vmax / 1e4, vmax=vmax), cmap=cmap, shading="nearest")
        ax.set_title(name)
        ax.set_aspect(aspect)
        ax.set_xlabel("lon")
        ax.set_ylabel("lat")
        fig.colorbar(mesh, ax=ax, extend="min", shrink=0.8)
    flat_axes[-1].axis("off")
    fig.tight_layout()
    tmp = path.with_name(path.name + ".tmp")
    fig.savefig(tmp, format="png", dpi=150)
    plt.close(fig)
    os.replace(tmp, path)


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def state_outline_files():
    shapefiles = sorted(wbd.BOUNDARIES_DIR.rglob("*.shp"))
    states = [p for p in shapefiles if "state" in p.name.lower()]
    if len(states) != 1:
        raise FileNotFoundError(f"expected one state shapefile, found {[str(p) for p in states]}")
    stem = states[0].with_suffix("")
    return [p for p in sorted(stem.parent.glob(stem.name + ".*")) if p.suffix in (".shp", ".dbf", ".shx", ".prj")]


def read_mask_geometry(path):
    gdf = gpd.read_file(path)
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    return gdf.to_crs("EPSG:4326")


def area_km2(geometry, crs="EPSG:4326"):
    series = gpd.GeoSeries([geometry], crs=crs).to_crs(counties.AREA_CRS)
    return float(series.area.iloc[0] / 1e6)


def _library_versions():
    names = ("numpy", "pandas", "xarray", "netCDF4", "geopandas", "shapely", "pyproj", "matplotlib", "openpyxl")
    versions = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _previous_arrays(path):
    if not Path(path).exists():
        return None
    with xr.open_dataset(path) as ds:
        return {name: ds[name].values.copy() for name in MAPS}


def run(force=False):
    config.ensure_dirs()
    required = {
        "census centroids": population.RAW_PATH,
        "huc4 mask": wbd.MASK_PATH,
        "county zip": counties.COUNTY_ZIP,
        "consumption workbook": config.CONSUMPTION_XLSX,
    }
    for label, path in required.items():
        if not Path(path).exists():
            raise FileNotFoundError(f"{label}: {path}")
    rows = []

    def add(section, metric, value):
        rows.append({"section": section, "metric": metric, "value": value})

    lat, lon = climate_source.grid_axes()
    land, probe_counts, differing = climate_source.probe_land_masks()
    if differing:
        raise GuardError(f"land mask differs in probe months: {differing}")
    n_land = int(land.sum())
    for key, count in probe_counts.items():
        add("grid", f"land_cells_{key}", count)
    add("grid", "n_lat", len(lat))
    add("grid", "n_lon", len(lon))
    add("grid", "n_land_cells", n_land)

    info = climate_source.load_or_compute_climatology(land, force=force)
    clim = info["clim"]
    add("climatology", "units", info["units"])
    add("climatology", "n_months", info["n_months"])
    add("climatology", "n_days", info["n_days"])
    add("climatology", "reused_cache", info["reused"])
    add("climatology", "sources_digest", info["digest"])
    for label, count in info["counts"].items():
        add("climatology", f"count_{label}", count)

    area = cell_areas_km2(lat, lon)
    area_land = np.where(land, area, np.nan)

    bg = population.load_ca_block_groups()
    summary = population.check_block_groups(bg)
    if summary["rows"] != CA_BLOCK_GROUPS or summary["total_population"] != CA_POPULATION:
        raise GuardError(f"block-group totals differ from the known facts: {summary}")
    if summary["zero_population_rows"] != CA_ZERO_POPULATION or summary["missing_coordinate_rows"] != 0:
        raise GuardError(f"zero-population or missing-coordinate counts differ: {summary}")
    w_h, h_stats = build_w_h(bg["LATITUDE"].values, bg["LONGITUDE"].values, bg["POPULATION"].values, lat, lon, land)
    if int(round(h_stats["total_population_assigned"])) != CA_POPULATION:
        raise GuardError(f"assigned population {h_stats['total_population_assigned']} differs from {CA_POPULATION}")
    for metric, value in h_stats.items():
        add("W_H", metric, value)

    mask_gdf = read_mask_geometry(wbd.MASK_PATH)
    mask_union = mask_gdf.geometry.union_all()
    inside = inside_polygons(mask_union, lat, lon) & land
    w_d = build_w_d(clim, land, inside)
    add("W_D", "n_inside_cells", int(inside.sum()))
    if "huc4" in mask_gdf.columns:
        for _, feature in mask_gdf.iterrows():
            count = int((inside_polygons(feature.geometry, lat, lon) & land).sum())
            add("W_D", f"n_inside_cells_huc4_{feature['huc4']}", count)
    polygon_km2 = area_km2(mask_union)
    cells_km2 = float(area[inside].sum())
    add("W_D", "mask_polygon_area_km2", polygon_km2)
    add("W_D", "inside_cell_area_km2", cells_km2)
    add("W_D", "inside_cell_to_polygon_area_ratio", cells_km2 / polygon_km2)
    mask_precip = float((area[inside] * clim[inside]).sum() / area[inside].sum() * DAYS_PER_YEAR)
    add("W_D", "mean_annual_precip_mm_area_weighted", mask_precip)
    with_area = clim[inside] * area[inside]
    with_area = with_area / with_area.sum()
    add("W_D", "max_relative_change_if_area_factor", float(np.abs(with_area / w_d[inside] - 1.0).max()))

    rw1 = build_rw1(clim, land)
    rw2 = build_rw2(area, land)
    state_gdf, state_source = wbd.find_california_boundary()
    state_km2 = float(state_gdf.to_crs(counties.AREA_CRS).area.sum() / 1e6)
    land_km2 = float(area[land].sum())
    ratio = land_km2 / state_km2
    state_precip = float((rw2[land] * clim[land]).sum() * DAYS_PER_YEAR)
    add("RW1", "n_cells_positive", int((rw1 > 0).sum()))
    add("RW2", "total_land_cell_area_km2", land_km2)
    add("RW2", "state_outline_area_km2", state_km2)
    add("RW2", "land_to_state_area_ratio", ratio)
    add("RW2", "state_outline_source", state_source)
    add("RW2", "statewide_mean_annual_precip_mm_area_weighted", state_precip)
    guards = {
        "area_ratio": AREA_RATIO_RANGE[0] <= ratio <= AREA_RATIO_RANGE[1],
        "statewide_precip": PRECIP_RANGE_MM[0] <= state_precip <= PRECIP_RANGE_MM[1],
        "w_d_area_ratio": AREA_RATIO_RANGE[0] <= cells_km2 / polygon_km2 <= AREA_RATIO_RANGE[1],
    }
    if not guards["area_ratio"]:
        raise GuardError(f"land area to state outline area ratio {ratio:.4f} is outside {AREA_RATIO_RANGE}")
    if not guards["statewide_precip"]:
        raise GuardError(f"statewide mean annual precipitation {state_precip:.1f} mm is outside {PRECIP_RANGE_MM}")

    preview = counties.workbook_preview(config.CONSUMPTION_XLSX)
    for sheet, frame in preview.items():
        add("consumption_layout", f"sheet:{sheet}", f"{frame.shape[1]} columns")
        for index, record in enumerate(frame.itertuples(index=False)):
            add("consumption_layout", f"sheet:{sheet} row{index}", " | ".join("" if pd.isna(v) else str(v) for v in record))
    county_gdf = counties.load_ca_counties()
    annual, units = counties.read_consumption(config.CONSUMPTION_XLSX, list(county_gdf["key"]))
    mean_annual, shares = counties.county_shares(annual, list(county_gdf["key"]))
    rw3, n_cells, fallback, n_nearest = counties.build_rw3(lat, lon, land, area, county_gdf, shares.values)
    add("RW3", "n_counties", len(county_gdf))
    add("RW3", "consumption_units", units)
    add("RW3", "n_land_cells_nearest_county_rule", n_nearest)
    add("RW3", "share_land_cells_nearest_county_rule", n_nearest / n_land)
    add("RW3", "n_fallback_counties", int(fallback.sum()))
    if n_nearest / n_land > counties.NEAREST_COUNTY_MAX_SHARE:
        raise GuardError(f"{n_nearest} land cells needed the nearest-county rule ({n_nearest / n_land:.4f})")
    county_table = pd.DataFrame(
        {
            "county_fips": county_gdf["county_fips"],
            "county_name": county_gdf["county_name"],
            "mean_annual_consumption": mean_annual.values,
            "units": units,
            "share": shares.values,
            "n_cells": n_cells,
            "fallback_flag": fallback,
        }
    )

    maps = {"W_H": w_h, "W_D": w_d, "RW1": rw1, "RW2": rw2, "RW3": rw3}
    previous = _previous_arrays(WEIGHTS_PATH)
    identical = None if previous is None else all(np.array_equal(previous[k], maps[k]) for k in MAPS)
    attrs = {
        **{f"{name}_description": text for name, text in DESCRIPTIONS.items()},
        "W_H_vintage": "2020 Census block-group population-weighted centroids",
        "climatology_period": "1951-2025",
        "climatology_units": info["units"],
        "sources_digest": info["digest"],
    }
    arrays = {
        "land_mask": land.astype("int8"),
        "huc_mask": inside.astype("int8"),
        "cell_area_km2": area_land,
        "prcp_clim_mm_day": np.where(land, clim, np.nan),
        **maps,
    }
    save_weights(WEIGHTS_PATH, lat, lon, arrays, attrs)

    sanity = sanity_table(maps, lat, lon)
    overlap = overlap_table(maps)
    atomic.write_csv(sanity, SANITY_PATH, index=False)
    atomic.write_csv(overlap, OVERLAP_PATH, index_label="map")
    atomic.write_csv(county_table, RW3_COUNTIES_PATH, index=False)
    save_figure(maps, lat, lon, FIGURE_PATH)

    add("climatology", "mean_annual_precip_mm_statewide_area_weighted", state_precip)
    atomic.write_csv(pd.DataFrame(rows), REPORT_PATH, index=False)

    input_files = {
        "census_centroids": [population.RAW_PATH],
        "huc4_mask": [wbd.MASK_PATH],
        "state_outline": state_outline_files(),
        "county_zip": [counties.COUNTY_ZIP],
        "consumption_workbook": [config.CONSUMPTION_XLSX],
    }
    log = {
        "run_timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "python": sys.version,
        "platform": platform.platform(),
        "libraries": _library_versions(),
        "input_sha256": {
            key: {Path(p).name: sha256_of(p) for p in paths} for key, paths in input_files.items()
        },
        "key_numbers": {
            "n_land_cells": n_land,
            "units": info["units"],
            "sources_digest": info["digest"],
            "n_block_groups": h_stats["n_block_groups"],
            "total_population_assigned": h_stats["total_population_assigned"],
            "w_d_inside_cells": int(inside.sum()),
            "land_to_state_area_ratio": ratio,
            "statewide_mean_annual_precip_mm": state_precip,
            "w_d_polygon_area_ratio": cells_km2 / polygon_km2,
            "nearest_county_cells": n_nearest,
            "fallback_counties": int(fallback.sum()),
        },
    }
    atomic.write_text(json.dumps(log, indent=2) + "\n", LOG_PATH)

    return {
        "maps": maps,
        "land": land,
        "lat": lat,
        "lon": lon,
        "info": info,
        "h_stats": h_stats,
        "summary": summary,
        "probe_counts": probe_counts,
        "differing": differing,
        "guards": guards,
        "ratio": ratio,
        "state_precip": state_precip,
        "wd_ratio": cells_km2 / polygon_km2,
        "n_counties": len(county_gdf),
        "n_nearest": n_nearest,
        "n_land": n_land,
        "n_fallback": int(fallback.sum()),
        "identical_to_previous": identical,
        "sanity": sanity,
        "overlap": overlap,
        "report": pd.DataFrame(rows),
        "county_table": county_table,
        "inside": inside,
    }

