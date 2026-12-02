import re

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from pyproj import Transformer

from componergy.daily import config

COUNTY_ZIP = config.DATA_RAW / "census" / "cb_2020_us_county_500k.zip"
STATE_FIPS = "06"
EXPECTED_COUNTIES = 58
FIRST_YEAR = 2015
LAST_YEAR = 2024
TOTAL_TOLERANCE = 1e-3
NEAREST_COUNTY_MAX_SHARE = 0.01
AREA_CRS = "EPSG:3310"

TOTAL_SECTORS = {"total", "all", "all sectors", "total all sectors", "all sector"}
NON_COUNTY_NAMES = {"total", "california", "state total", "statewide", "all counties", "state", "grand total"}
HEADER_SCAN_ROWS = 10


class CountyError(Exception):
    pass


def normalize_name(name):
    text = " ".join(str(name).strip().casefold().split())
    if text.endswith(" county"):
        text = text[: -len(" county")].strip()
    return text


def load_ca_counties(path=None):
    path = COUNTY_ZIP if path is None else path
    source = f"zip://{path}" if str(path).endswith(".zip") else str(path)
    gdf = gpd.read_file(source)
    gdf = gdf[gdf["STATEFP"] == STATE_FIPS]
    if len(gdf) != EXPECTED_COUNTIES:
        raise CountyError(f"expected {EXPECTED_COUNTIES} California counties, found {len(gdf)}")
    gdf = gdf.set_crs("EPSG:4326", allow_override=True)
    out = gdf[["GEOID", "NAME", "geometry"]].rename(columns={"GEOID": "county_fips", "NAME": "county_name"})
    out = out.sort_values("county_fips").reset_index(drop=True)
    out["key"] = out["county_name"].map(normalize_name)
    if out["key"].nunique() != EXPECTED_COUNTIES:
        raise CountyError("county names are not unique after normalization")
    return out


def workbook_preview(path, rows=5):
    sheets = pd.read_excel(path, sheet_name=None, header=None, nrows=rows)
    return {name: frame for name, frame in sheets.items()}


def _find_header(raw):
    for index in range(min(HEADER_SCAN_ROWS, len(raw))):
        cells = [str(c).strip().casefold() for c in raw.iloc[index].tolist()]
        if "year" in cells and any("county" in c for c in cells):
            return index
    return None


def _pick(columns, exact, contains=(), exclude=()):
    lowered = {c: c.casefold() for c in columns}
    for name in exact:
        for column, text in lowered.items():
            if text == name:
                return column
    for column, text in lowered.items():
        if any(token in text for token in contains) and not any(token in text for token in exclude):
            return column
    return None


def _units_of(column):
    match = re.search(r"\(([^)]*)\)", column)
    return match.group(1).strip() if match else "unspecified"


def parse_consumption(raw, county_keys, first_year=FIRST_YEAR, last_year=LAST_YEAR):
    header = _find_header(raw)
    if header is None:
        raise CountyError(f"no header row with year and county columns; first rows:\n{raw.head(HEADER_SCAN_ROWS)}")
    frame = raw.iloc[header + 1 :].copy()
    frame.columns = [str(c).strip() for c in raw.iloc[header].tolist()]
    columns = list(frame.columns)
    year_col = _pick(columns, ["year"])
    month_col = _pick(columns, ["month"])
    county_col = _pick(columns, ["countyname", "county name", "county"], contains=["county"], exclude=["num", "fips", "code", "number"])
    sector_col = _pick(columns, ["sector"], contains=["sector"])
    value_col = _pick(columns, [], contains=["mwh"]) or _pick(columns, [], contains=["kwh"])
    if year_col is None or county_col is None:
        raise CountyError(f"cannot identify year and county columns in {columns}")
    frame[year_col] = pd.to_numeric(frame[year_col], errors="coerce")
    frame = frame[frame[year_col].notna()].copy()
    frame[year_col] = frame[year_col].astype(int)
    if month_col is not None:
        frame[month_col] = pd.to_numeric(frame[month_col], errors="coerce")
        frame = frame[frame[month_col].notna()].copy()
        frame[month_col] = frame[month_col].astype(int)
    frame = frame[(frame[year_col] >= first_year) & (frame[year_col] <= last_year)].copy()
    if frame.empty:
        raise CountyError(f"no rows between {first_year} and {last_year}")
    id_columns = {c for c in (year_col, month_col, county_col, sector_col) if c is not None}
    for column in columns:
        lowered = column.casefold()
        if any(token in lowered for token in ("planning", "num", "fips", "code")):
            id_columns.add(column)
    if value_col is not None:
        units = _units_of(value_col)
        frame["_value"] = pd.to_numeric(frame[value_col], errors="coerce")
        frame["_sector"] = frame[sector_col].astype(str).str.strip().str.casefold() if sector_col is not None else "_annual"
        extra = [c for c in (month_col,) if c is not None]
        frame = frame[[year_col, county_col, "_sector", "_value", *extra]].copy()
    else:
        wide = [c for c in columns if c not in id_columns and pd.to_numeric(frame[c], errors="coerce").notna().any()]
        if not wide:
            raise CountyError(f"no consumption column found in {columns}")
        units = "unspecified"
        keep = [c for c in (year_col, month_col, county_col) if c is not None]
        frame = frame[[*keep, *wide]].melt(id_vars=keep, value_vars=wide, var_name="_sector", value_name="_value")
        frame["_value"] = pd.to_numeric(frame["_value"], errors="coerce")
        frame["_sector"] = frame["_sector"].astype(str).str.strip().str.casefold()
    if frame["_value"].isna().any():
        raise CountyError(f"{int(frame['_value'].isna().sum())} rows have a missing consumption value")
    frame["key"] = frame[county_col].map(normalize_name)
    frame = frame[~frame["key"].isin(NON_COUNTY_NAMES)].copy()
    unmatched = sorted(set(frame["key"]) - set(county_keys))
    if unmatched:
        raise CountyError(f"county names with no Census match: {unmatched}")
    missing = sorted(set(county_keys) - set(frame["key"]))
    if missing:
        raise CountyError(f"counties absent from the workbook: {missing}")
    group = ["key", year_col] + ([month_col] if month_col is not None else [])
    is_total = frame["_sector"].isin(TOTAL_SECTORS)
    sector_sum = frame[~is_total].groupby(group)["_value"].sum()
    total_rows = frame[is_total].groupby(group)["_value"].sum()
    if len(total_rows):
        if len(sector_sum):
            joined = pd.concat([total_rows.rename("total"), sector_sum.rename("sectors")], axis=1)
            both = joined.dropna()
            relative = (both["total"] - both["sectors"]).abs() / both["total"].abs().where(both["total"] != 0, 1.0)
            if (relative > TOTAL_TOLERANCE).any():
                worst = relative.idxmax()
                raise CountyError(f"sector sum differs from the total row by more than 0.1 percent, worst at {worst}")
        if len(sector_sum) and set(sector_sum.index) - set(total_rows.index):
            raise CountyError("some county periods have sector rows but no total row")
        values = total_rows
    else:
        values = sector_sum
    values = values.reset_index()
    values = values.rename(columns={year_col: "year", "_value": "consumption"})
    if month_col is not None:
        values = values.rename(columns={month_col: "month"})
        values["month"] = values["month"].astype(int)
        months = values.groupby(["key", "year"])["month"].agg(lambda s: sorted(set(s)))
        gaps = {idx: m for idx, m in months.items() if m != list(range(1, 13))}
        expected = {(k, y) for k in county_keys for y in range(first_year, last_year + 1)}
        absent = sorted(expected - set(months.index))
        if gaps or absent:
            raise CountyError(f"incomplete county-years: partial={dict(list(gaps.items())[:10])} absent={absent[:10]}")
        annual = values.groupby(["key", "year"], as_index=False)["consumption"].sum()
    else:
        annual = values.groupby(["key", "year"], as_index=False)["consumption"].sum()
        expected = {(k, y) for k in county_keys for y in range(first_year, last_year + 1)}
        absent = sorted(expected - set(zip(annual["key"], annual["year"])))
        if absent:
            raise CountyError(f"incomplete county-years: absent={absent[:10]}")
    return annual, units


def read_consumption(path, county_keys, first_year=FIRST_YEAR, last_year=LAST_YEAR):
    sheets = pd.read_excel(path, sheet_name=None, header=None)
    usable = {name: frame for name, frame in sheets.items() if _find_header(frame) is not None}
    if len(usable) != 1:
        raise CountyError(f"expected exactly one usable sheet, found {sorted(usable)} among {sorted(sheets)}")
    raw = next(iter(usable.values()))
    return parse_consumption(raw, county_keys, first_year, last_year)


def county_shares(annual, county_keys):
    mean_annual = annual.groupby("key")["consumption"].mean().reindex(list(county_keys))
    if mean_annual.isna().any() or (mean_annual < 0).any() or mean_annual.sum() <= 0:
        raise CountyError("county mean annual consumption is missing, negative or all zero")
    return mean_annual, mean_annual / mean_annual.sum()


def _grids(lat, lon):
    lat_grid, lon_grid = np.meshgrid(np.asarray(lat, dtype="float64"), np.asarray(lon, dtype="float64"), indexing="ij")
    return lat_grid, lon_grid


def assign_cells_to_counties(lat, lon, land, counties):
    lat_grid, lon_grid = _grids(lat, lon)
    owner = np.full(land.shape, -1, dtype="int64")
    for index, geometry in enumerate(counties.geometry.values):
        inside = shapely.contains_xy(geometry, lon_grid, lat_grid) & land & (owner < 0)
        owner[inside] = index
    unassigned = land & (owner < 0)
    n_nearest = int(unassigned.sum())
    if n_nearest:
        transformer = Transformer.from_crs("EPSG:4326", AREA_CRS, always_xy=True)
        x, y = transformer.transform(lon_grid[unassigned], lat_grid[unassigned])
        points = shapely.points(x, y)
        projected = counties.to_crs(AREA_CRS).geometry.values
        distances = np.stack([shapely.distance(geometry, points) for geometry in projected])
        owner[unassigned] = distances.argmin(axis=0)
    return owner, n_nearest


def _nearest_land_cell(lat, lon, land, point):
    lat_grid, lon_grid = _grids(lat, lon)
    transformer = Transformer.from_crs("EPSG:4326", AREA_CRS, always_xy=True)
    land_flat = np.flatnonzero(land.ravel())
    x, y = transformer.transform(lon_grid.ravel()[land_flat], lat_grid.ravel()[land_flat])
    px, py = transformer.transform(point.x, point.y)
    return int(land_flat[np.argmin((x - px) ** 2 + (y - py) ** 2)])


def build_rw3(lat, lon, land, area, counties, shares):
    shares = np.asarray(shares, dtype="float64")
    owner, n_nearest = assign_cells_to_counties(lat, lon, land, counties)
    weights = np.zeros(land.shape, dtype="float64")
    n_cells = np.zeros(len(counties), dtype="int64")
    fallback = np.zeros(len(counties), dtype=bool)
    for index in range(len(counties)):
        members = owner == index
        if members.any():
            weights[members] = shares[index] * area[members] / area[members].sum()
            n_cells[index] = int(members.sum())
        else:
            point = counties.geometry.values[index].representative_point()
            cell = _nearest_land_cell(lat, lon, land, point)
            weights.ravel()[cell] += shares[index]
            n_cells[index] = 1
            fallback[index] = True
    return weights, n_cells, fallback, n_nearest
