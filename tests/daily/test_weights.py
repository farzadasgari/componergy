import numpy as np
import pandas as pd
import pytest
import xarray as xr
from shapely.geometry import box

from componergy.daily import config
from componergy.daily.data import climate_source, population, weights

R = weights.R_KM


def test_nearest_nonuniform_ascending_and_descending_with_tie():
    axis = np.array([0.0, 1.0, 3.0, 4.0])
    points = np.array([0.4, 0.6, 2.0, 3.4, 3.6, 10.0, -5.0])
    assert weights.nearest_axis_index(points, axis).tolist() == [0, 1, 1, 2, 3, 3, 0]
    descending = axis[::-1].copy()
    result = weights.nearest_axis_index(points, descending)
    assert descending[result].tolist() == [0.0, 1.0, 3.0, 3.0, 4.0, 4.0, 0.0]


def test_tie_goes_to_lower_index():
    ascending = np.array([0.0, 1.0, 3.0])
    assert weights.nearest_axis_index(np.array([2.0]), ascending).tolist() == [1]
    descending = np.array([3.0, 1.0, 0.0])
    assert weights.nearest_axis_index(np.array([2.0]), descending).tolist() == [0]


def grid():
    lat = np.array([34.0, 34.1, 34.3, 34.4])
    lon = np.array([-120.0, -119.9, -119.7])
    land = np.ones((4, 3), dtype=bool)
    return lat, lon, land


def test_land_constrained_assignment_counts_and_conserves():
    lat, lon, land = grid()
    land[1, 1] = False
    lat_pts = np.array([34.1, 34.0, 34.4])
    lon_pts = np.array([-119.9, -120.0, -119.7])
    pop = np.array([10.0, 5.0, 1.0])
    flat, free, reassigned = weights.assign_to_cells(lat_pts, lon_pts, lat, lon, land)
    assert reassigned.tolist() == [True, False, False]
    assert land.ravel()[flat].all()
    assert flat[1] == 0 and flat[2] == 11
    w, stats = weights.build_w_h(lat_pts, lon_pts, pop, lat, lon, land)
    assert stats["n_reassigned_not_land"] == 1
    assert stats["pop_reassigned_not_land"] == 10.0
    assert stats["total_population_assigned"] == 16.0
    assert w.sum() == pytest.approx(1.0)
    assert w[1, 1] == 0.0


def test_w_h_hand_computed_and_zero_population_inert():
    lat, lon, land = grid()
    lat_pts = np.array([34.0, 34.02, 34.3, 34.41, 34.1])
    lon_pts = np.array([-120.0, -119.98, -119.7, -119.69, -119.9])
    pop = np.array([30.0, 10.0, 40.0, 20.0, 0.0])
    w, stats = weights.build_w_h(lat_pts, lon_pts, pop, lat, lon, land)
    expected = np.zeros((4, 3))
    expected[0, 0] = 40 / 100
    expected[2, 2] = 40 / 100
    expected[3, 2] = 20 / 100
    assert np.allclose(w, expected)
    assert stats["n_zero_pop"] == 1
    assert w.sum() == pytest.approx(1.0)
    assert stats["n_cells_positive"] == 3
    w2, _ = weights.build_w_h(lat_pts[:4], lon_pts[:4], pop[:4], lat, lon, land)
    assert np.array_equal(w, w2)


def test_w_h_outside_bbox_raises():
    lat, lon, land = grid()
    with pytest.raises(ValueError):
        weights.build_w_h(np.array([40.0]), np.array([-119.9]), np.array([1.0]), lat, lon, land)


def test_w_d_support_proportion_and_errors():
    lat, lon, land = grid()
    land[0, 0] = False
    clim = np.arange(1.0, 13.0).reshape(4, 3)
    inside = np.zeros((4, 3), dtype=bool)
    inside[1:3, :] = True
    inside[0, 0] = True
    w = weights.build_w_d(clim, land, inside)
    support = inside & land
    assert w.sum() == pytest.approx(1.0)
    assert (w[~support] == 0).all()
    ratio = w[support] / clim[support]
    assert np.allclose(ratio, ratio[0])
    bad = clim.copy()
    bad[1, 1] = 0.0
    with pytest.raises(ValueError):
        weights.build_w_d(bad, land, inside)
    bad[1, 1] = np.nan
    with pytest.raises(ValueError):
        weights.build_w_d(bad, land, inside)


def test_rw1_sum_and_proportion():
    lat, lon, land = grid()
    land[0, 0] = False
    clim = np.where(land, np.arange(1.0, 13.0).reshape(4, 3), np.nan)
    w = weights.build_rw1(clim, land)
    assert w.sum() == pytest.approx(1.0, abs=1e-15)
    assert w[0, 0] == 0.0
    ratio = w[land] / clim[land]
    assert np.allclose(ratio, ratio[0])


def test_cell_areas_cos_lat_ratio_and_block_total():
    step = 1.0 / 24.0
    lat = np.arange(32.0, 33.0, step) + step / 2
    lon = np.arange(-120.0, -119.0, step) + step / 2
    area = weights.cell_areas_km2(lat, lon)
    i, j = 2, 20
    ratio = area[i, 0] / area[j, 0]
    assert ratio == pytest.approx(np.cos(np.radians(lat[i])) / np.cos(np.radians(lat[j])), rel=1e-3)
    expected = R**2 * np.radians(1.0) * (np.sin(np.radians(33.0)) - np.sin(np.radians(32.0)))
    assert area.sum() == pytest.approx(expected, rel=1e-9)


def test_cell_areas_nonuniform_axes_and_descending_lat():
    lat = np.array([32.0, 32.1, 32.4, 32.5, 32.9])
    lon = np.array([-120.0, -119.9, -119.5, -119.0])
    area = weights.cell_areas_km2(lat, lon)
    lat_edges = weights.cell_edges(lat)
    lon_edges = weights.cell_edges(lon)
    expected = R**2 * np.radians(lon_edges[-1] - lon_edges[0]) * (np.sin(np.radians(lat_edges[-1])) - np.sin(np.radians(lat_edges[0])))
    assert area.sum() == pytest.approx(expected, rel=1e-12)
    flipped = weights.cell_areas_km2(lat[::-1], lon)
    assert np.allclose(flipped, area[::-1])


def test_rw2_proportional_to_area():
    lat, lon, land = grid()
    land[3, 2] = False
    area = weights.cell_areas_km2(lat, lon)
    w = weights.build_rw2(area, land)
    assert w.sum() == pytest.approx(1.0)
    assert w[3, 2] == 0.0
    assert np.allclose(w[land] / area[land], (w[land] / area[land])[0])


def test_inside_polygons_matches_box():
    lat, lon, land = grid()
    inside = weights.inside_polygons(box(-120.05, 34.05, -119.85, 34.35), lat, lon)
    assert inside.sum() == 4
    assert inside[1:3, 0:2].all()


def make_weights_dataset():
    lat, lon, land = grid()
    w = np.zeros((4, 3))
    w[1, 1] = 0.25
    w[2, 2] = 0.75
    return xr.Dataset({"W_X": (("lat", "lon"), w)}, coords={"lat": lat, "lon": lon})


def test_weighted_mean_correct_and_ignores_nan_outside_support():
    ds = make_weights_dataset()
    values = np.ones((2, 4, 3))
    values[0, 1, 1] = 4.0
    values[0, 2, 2] = 8.0
    values[1, 0, 0] = np.nan
    values[1, 1, 1] = 2.0
    values[1, 2, 2] = 2.0
    field = xr.DataArray(values, dims=("time", "lat", "lon"), coords={"time": [0, 1], "lat": ds["lat"], "lon": ds["lon"]})
    result = weights.weighted_mean(field, "W_X", weights=ds)
    assert result.dims == ("time",)
    assert result.values.tolist() == pytest.approx([0.25 * 4 + 0.75 * 8, 2.0])


def test_weighted_mean_raises_on_nan_inside_support():
    ds = make_weights_dataset()
    values = np.ones((4, 3))
    values[2, 2] = np.nan
    field = xr.DataArray(values, dims=("lat", "lon"), coords={"lat": ds["lat"], "lon": ds["lon"]})
    with pytest.raises(ValueError):
        weights.weighted_mean(field, "W_X", weights=ds)


def test_weighted_mean_raises_on_coordinate_mismatch():
    ds = make_weights_dataset()
    lat = ds["lat"].values.copy()
    lat[1] += 1e-9
    field = xr.DataArray(np.ones((4, 3)), dims=("lat", "lon"), coords={"lat": lat, "lon": ds["lon"]})
    with pytest.raises(ValueError):
        weights.weighted_mean(field, "W_X", weights=ds)


def test_save_and_load_roundtrip_deterministic_no_tmp(tmp_path):
    lat, lon, land = grid()
    arrays = {"W_H": np.where(land, 1.0 / 12, 0.0), "land_mask": land.astype("int8")}
    first = tmp_path / "a.nc"
    second = tmp_path / "b.nc"
    for path in (first, second):
        weights.save_weights(path, lat, lon, arrays, {"sources_digest": "x"})
    a = weights.load_weights(first)
    b = weights.load_weights(second)
    assert np.array_equal(a["W_H"].values, b["W_H"].values)
    assert np.array_equal(a["lat"].values, lat) and np.array_equal(a["lon"].values, lon)
    assert first.read_bytes() == second.read_bytes()
    assert not list(tmp_path.glob("*.tmp"))


def test_build_twice_gives_identical_arrays():
    lat, lon, land = grid()
    land[1, 1] = False
    rng = np.random.default_rng(0)
    lat_pts = rng.uniform(34.0, 34.4, 50)
    lon_pts = rng.uniform(-120.0, -119.7, 50)
    pop = rng.integers(0, 100, 50).astype(float)
    pop[0] = 1.0
    first, _ = weights.build_w_h(lat_pts, lon_pts, pop, lat, lon, land)
    second, _ = weights.build_w_h(lat_pts, lon_pts, pop, lat, lon, land)
    assert np.array_equal(first, second)


def test_sanity_and_overlap_tables():
    lat, lon, land = grid()
    area = weights.cell_areas_km2(lat, lon)
    w = weights.build_rw2(area, land)
    maps = {name: w for name in weights.MAPS}
    table = weights.sanity_table(maps, lat, lon)
    assert table["n_cells_positive"].tolist() == [12] * 5
    assert table["sum"].iloc[0] == pytest.approx(1.0)
    overlap = weights.overlap_table(maps)
    assert overlap.shape == (5, 5)
    assert np.allclose(overlap.values, 1.0)


def test_save_figure_is_atomic(tmp_path):
    lat, lon, land = grid()
    area = weights.cell_areas_km2(lat, lon)
    w = weights.build_rw2(area, land)
    path = tmp_path / "fig" / "maps.png"
    weights.save_figure({name: w for name in weights.MAPS}, lat, lon, path)
    assert path.stat().st_size > 0
    assert not list(tmp_path.rglob("*.tmp"))


def real_product():
    if not weights.WEIGHTS_PATH.exists():
        pytest.skip("weights_ca.nc is missing")
    return weights.load_weights()


def test_real_weights_coordinates_equal_crop():
    ds = real_product()
    path, _ = climate_source.source_for(1951, 1)
    if not path.exists():
        pytest.skip("1951-01 crop is missing")
    with xr.open_dataset(path) as crop:
        assert np.array_equal(ds["lat"].values, crop["lat"].values)
        assert np.array_equal(ds["lon"].values, crop["lon"].values)


def test_real_weights_sums_and_supports():
    ds = real_product()
    land = ds["land_mask"].values.astype(bool)
    huc = ds["huc_mask"].values.astype(bool)
    for name in weights.MAPS:
        w = ds[name].values
        assert abs(w.sum() - 1.0) <= 1e-12
        assert (w >= 0).all()
        assert not np.isnan(w).any()
    for name in ("W_H", "RW1", "RW2", "RW3"):
        assert not (ds[name].values[~land] > 0).any()
    assert not (ds["W_D"].values[~(land & huc)] > 0).any()
    assert ds["cell_area_km2"].values[land].min() > 0
    assert np.isnan(ds["cell_area_km2"].values[~land]).all()


def test_real_report_population():
    if not weights.REPORT_PATH.exists():
        pytest.skip("weights_report.csv is missing")
    report = pd.read_csv(weights.REPORT_PATH)
    row = report[(report["section"] == "W_H") & (report["metric"] == "total_population_assigned")]
    assert int(round(float(row["value"].iloc[0]))) == weights.CA_POPULATION


def test_real_block_group_facts():
    if not population.RAW_PATH.exists():
        pytest.skip("census file is missing")
    df = population.load_ca_block_groups()
    assert len(df) == weights.CA_BLOCK_GROUPS
    assert int(df["POPULATION"].sum()) == weights.CA_POPULATION
    zero = df[df["POPULATION"] == 0]
    assert len(zero) == weights.CA_ZERO_POPULATION
    assert zero[["LATITUDE", "LONGITUDE"]].notna().all().all()


def test_default_weights_path_in_processed():
    assert weights.WEIGHTS_PATH.parent == config.DATA_PROCESSED
