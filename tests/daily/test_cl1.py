import os

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from componergy.daily import config
from componergy.daily.data import climate_source, counties, weights
from scripts.daily import run_weights, verify_weights


def test_digest_changes_with_mtime_at_same_size(tmp_path, monkeypatch):
    path = tmp_path / "month.nc"
    path.write_bytes(b"abcd")
    os.utime(path, ns=(1_000_000_000, 1_000_000_000))
    monkeypatch.setattr(climate_source, "source_for", lambda year, month: (path, "local_crop"))
    first, _ = climate_source.sources_digest([(1951, 1)])
    assert climate_source.sources_digest([(1951, 1)])[0] == first
    path.write_bytes(b"wxyz")
    os.utime(path, ns=(1_000_000_001, 1_000_000_001))
    assert climate_source.sources_digest([(1951, 1)])[0] != first


def toy_weights(first=0.25):
    w = np.zeros((3, 4))
    w[0, 1] = first
    w[2, 3] = 1.0 - first
    return xr.Dataset({"W_X": (("lat", "lon"), w)}, coords={"lat": [34.0, 34.1, 34.2], "lon": [-120.0, -119.9, -119.8, -119.7]})


def toy_field(ds, days):
    values = np.random.default_rng(0).random((days, 3, 4)).astype("float32")
    return xr.DataArray(values, dims=("time", "lat", "lon"), coords={"time": np.arange(days), "lat": ds["lat"], "lon": ds["lon"]})


@pytest.mark.parametrize("days", [1, 31, 32, 400])
def test_weighted_mean_chunked_equals_one_shot(days):
    ds = toy_weights()
    field = toy_field(ds, days)
    w = ds["W_X"].values
    one_shot = field.values[:, w > 0].astype("float64") @ w[w > 0]
    result = weights.weighted_mean(field, "W_X", weights=ds)
    assert result.dims == ("time",)
    assert np.abs(result.values - one_shot).max() <= 1e-12
    moved = weights.weighted_mean(field.transpose("lat", "lon", "time"), "W_X", weights=ds)
    assert np.abs(moved.values - one_shot).max() <= 1e-12


def test_weighted_mean_finds_nan_in_a_later_chunk():
    ds = toy_weights()
    field = toy_field(ds, 70)
    field.values[65, 0, 1] = np.nan
    with pytest.raises(ValueError):
        weights.weighted_mean(field, "W_X", weights=ds)


def test_parse_consumption_on_real_workbook():
    if not config.CONSUMPTION_XLSX.exists() or not counties.COUNTY_ZIP.exists():
        pytest.skip("consumption workbook or county zip is missing")
    keys = list(counties.load_ca_counties()["key"])
    annual, units = counties.read_consumption(config.CONSUMPTION_XLSX, keys)
    raw = pd.read_excel(config.CONSUMPTION_XLSX, header=1)
    raw = raw[(raw["Year"] >= counties.FIRST_YEAR) & (raw["Year"] <= counties.LAST_YEAR)]
    raw = raw.assign(key=raw["CountyName"].map(counties.normalize_name), year=raw["Year"].astype(int))
    monthly = raw.groupby(["key", "year", "Month"])["Consumption (MWh)"].sum().reset_index()
    expected = monthly.groupby(["key", "year"], as_index=False)["Consumption (MWh)"].sum()
    expected = expected.rename(columns={"Consumption (MWh)": "consumption"})
    assert units == "MWh"
    pd.testing.assert_frame_equal(annual, expected, check_dtype=False)


def test_consumption_path_is_defined_once():
    assert verify_weights.WORKBOOK == config.CONSUMPTION_XLSX
    assert not hasattr(weights, "CONSUMPTION_XLSX")
    assert config.CONSUMPTION_XLSX.name == "county_electricity_consumption_2008-2024.xlsx"


def test_regenerated_default_weights_are_seen(tmp_path, monkeypatch):
    path = tmp_path / "weights.nc"
    monkeypatch.setattr(weights, "WEIGHTS_PATH", path)
    ds = toy_weights(0.25)
    field = toy_field(ds, 2)
    ds.to_netcdf(path)
    before = weights.weighted_mean(field, "W_X")
    path.unlink()
    changed = toy_weights(0.75)
    changed.to_netcdf(path)
    after = weights.weighted_mean(field, "W_X")
    assert not np.array_equal(before.values, after.values)
    assert np.array_equal(after.values, weights.weighted_mean(field, "W_X", weights=changed).values)


def results_with(identical, reused):
    weight = np.array([[1.0]])
    return {
        "maps": {name: weight for name in weights.MAPS},
        "land": np.array([[True]]),
        "inside": np.array([[True]]),
        "summary": {"rows": 0, "zero_population_rows": 0},
        "h_stats": {"total_population_assigned": 0.0},
        "info": {"reused": reused, "n_months": 900, "n_days": 1},
        "differing": [],
        "probe_counts": {},
        "guards": {},
        "ratio": 1.0,
        "state_precip": 500.0,
        "wd_ratio": 1.0,
        "n_counties": 58,
        "n_nearest": 0,
        "n_land": 1,
        "n_fallback": 0,
        "identical_to_previous": identical,
    }


@pytest.mark.parametrize(
    "identical,reused,expected",
    [(None, False, "FIRST RUN"), (True, True, "PASS"), (False, True, "FAIL"), (True, False, "FAIL")],
)
def test_acceptance_item_7(identical, reused, expected):
    ok = run_weights.acceptance(results_with(identical, reused))[-1][1]
    assert run_weights.status_of(ok) == expected
