import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from componergy.daily.data import counties, weights

KEYS = ["san luis obispo", "los angeles"]


def write_workbook(path, frame, startrow=1):
    frame.to_excel(path, index=False, startrow=startrow, sheet_name="Data")
    return path


def monthly_frame(years=(2015, 2016), drop=None, name_b="Los Angeles County", total=False, total_scale=1.0):
    rows = []
    for year in years:
        for month in range(1, 13):
            for name, base in (("SAN LUIS OBISPO", 1.0), (name_b, 10.0)):
                for sector, value in (("Residential", 2.0), ("Commercial", 3.0)):
                    rows.append((year, month, "PGE", 1, name, sector, base * value))
                if total:
                    rows.append((year, month, "PGE", 1, name, "Total", base * 5.0 * total_scale))
    frame = pd.DataFrame(rows, columns=["Year", "Month", "Planning_area", "CountyNum", "CountyName", "Sector", "Consumption (MWh)"])
    if drop is not None:
        frame = frame.drop(frame[(frame["Year"] == drop[0]) & (frame["Month"] == drop[1]) & (frame["CountyName"] == "SAN LUIS OBISPO")].index)
    return frame


def read(path, years=(2015, 2016)):
    return counties.read_consumption(path, KEYS, years[0], years[-1])


def test_monthly_layout_aggregates_to_annual(tmp_path):
    path = write_workbook(tmp_path / "a.xlsx", monthly_frame())
    annual, units = read(path)
    assert units == "MWh"
    row = annual[(annual["key"] == "san luis obispo") & (annual["year"] == 2015)].iloc[0]
    assert row["consumption"] == pytest.approx(12 * 5.0)
    row = annual[(annual["key"] == "los angeles") & (annual["year"] == 2016)].iloc[0]
    assert row["consumption"] == pytest.approx(12 * 50.0)
    mean_annual, shares = counties.county_shares(annual, KEYS)
    assert shares.sum() == pytest.approx(1.0)
    assert shares["los angeles"] == pytest.approx(10.0 / 11.0)


def test_annual_layout_with_sector_rows(tmp_path):
    rows = [(y, n, s, v) for y in (2015, 2016) for n, b in (("San Luis Obispo", 1.0), ("Los Angeles", 10.0)) for s, v in (("Residential", 2.0 * b), ("Commercial", 3.0 * b))]
    frame = pd.DataFrame(rows, columns=["Year", "County", "Sector", "Consumption (MWh)"])
    annual, units = read(write_workbook(tmp_path / "b.xlsx", frame, startrow=0))
    assert units == "MWh"
    assert annual["consumption"].sum() == pytest.approx(2 * 5.0 + 2 * 50.0)


def test_annual_layout_with_sector_columns(tmp_path):
    frame = pd.DataFrame(
        {
            "Year": [2015, 2015, 2016, 2016],
            "County": ["San Luis Obispo", "Los Angeles", "San Luis Obispo", "Los Angeles"],
            "Residential": [2.0, 20.0, 2.0, 20.0],
            "Commercial": [3.0, 30.0, 3.0, 30.0],
        }
    )
    annual, _ = read(write_workbook(tmp_path / "c.xlsx", frame, startrow=0))
    assert annual["consumption"].sum() == pytest.approx(2 * 5.0 + 2 * 50.0)


def test_total_row_matches_sector_sum_and_is_used(tmp_path):
    path = write_workbook(tmp_path / "t.xlsx", monthly_frame(total=True))
    annual, _ = read(path)
    assert annual[annual["key"] == "san luis obispo"]["consumption"].iloc[0] == pytest.approx(12 * 5.0)


def test_total_row_mismatch_raises(tmp_path):
    path = write_workbook(tmp_path / "t.xlsx", monthly_frame(total=True, total_scale=1.01))
    with pytest.raises(counties.CountyError, match="0.1 percent"):
        read(path)


def test_incomplete_county_year_raises(tmp_path):
    path = write_workbook(tmp_path / "i.xlsx", monthly_frame(drop=(2016, 7)))
    with pytest.raises(counties.CountyError, match="incomplete"):
        read(path)


def test_non_matching_county_raises(tmp_path):
    path = write_workbook(tmp_path / "n.xlsx", monthly_frame(name_b="Atlantis"))
    with pytest.raises(counties.CountyError, match="atlantis"):
        read(path)


def test_normalize_name():
    assert counties.normalize_name("  Los Angeles County ") == "los angeles"
    assert counties.normalize_name("SAN LUIS OBISPO") == "san luis obispo"
    assert counties.normalize_name("San  Luis   Obispo") == "san luis obispo"


def make_counties():
    geoms = [box(-120.0, 34.0, -119.0, 35.0), box(-119.0, 34.0, -118.0, 35.0), box(-117.51, 34.51, -117.50, 34.52)]
    return gpd.GeoSeries(geoms, crs="EPSG:4326")


def test_rw3_two_counties_and_fallback():
    lat = np.array([34.1, 34.3, 34.5, 34.9])
    lon = np.array([-119.8, -119.4, -118.6, -118.2])
    land = np.ones((4, 4), dtype=bool)
    land[0, 0] = False
    area = weights.cell_areas_km2(lat, lon)
    gdf = gpd.GeoDataFrame({"geometry": make_counties()})
    shares = np.array([0.5, 0.3, 0.2])
    w, n_cells, fallback, n_nearest = counties.build_rw3(lat, lon, land, area, gdf, shares)
    assert w.sum() == pytest.approx(1.0)
    assert fallback.tolist() == [False, False, True]
    assert n_cells.tolist() == [7, 8, 1]
    assert n_nearest == 0
    west = np.zeros(land.shape, dtype=bool)
    west[:, :2] = True
    west &= land
    assert w[west].sum() == pytest.approx(0.5)
    assert w[:, 2:].sum() == pytest.approx(0.3 + 0.2)
    ratio = w[west] / area[west]
    assert np.allclose(ratio, ratio[0])
    assert (w[~land] == 0).all()
    assert (w[land] > 0).all()


def test_rw3_nearest_county_rule_counts_unassigned_cells():
    lat = np.array([34.5, 36.0])
    lon = np.array([-119.5, -118.5])
    land = np.ones((2, 2), dtype=bool)
    area = weights.cell_areas_km2(lat, lon)
    gdf = gpd.GeoDataFrame({"geometry": make_counties()[:2]})
    w, n_cells, fallback, n_nearest = counties.build_rw3(lat, lon, land, area, gdf, np.array([0.6, 0.4]))
    assert n_nearest == 2
    assert not fallback.any()
    assert w.sum() == pytest.approx(1.0)
    assert w[0, 0] == pytest.approx(0.6 * area[0, 0] / (area[0, 0] + area[1, 0]))


def test_real_counties_if_present():
    if not counties.COUNTY_ZIP.exists():
        pytest.skip("county zip not fetched")
    gdf = counties.load_ca_counties()
    assert len(gdf) == 58
    assert gdf["key"].is_unique
