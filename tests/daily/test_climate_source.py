import numpy as np
import pandas as pd
import pytest
import xarray as xr

from componergy.daily.data import climate_daily, climate_source

VARS = ("tmax", "tmin", "prcp", "tavg")


def make_month(path, year, month, lat, lon, land, fill=2.0):
    days = pd.date_range(f"{year}-{month:02d}-01", periods=pd.Timestamp(year, month, 1).days_in_month)
    values = np.where(land[None], fill, np.nan) * np.ones((len(days), len(lat), len(lon)))
    ds = xr.Dataset(
        {v: (("time", "lat", "lon"), values.copy(), {"units": "millimeter"}) for v in VARS},
        coords={"time": days, "lat": lat, "lon": lon},
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(path)


@pytest.fixture
def synthetic(tmp_path, monkeypatch):
    monkeypatch.setattr(climate_daily, "CA_DIR", tmp_path / "ca")
    monkeypatch.setattr(climate_daily, "CURRENT_DIR", tmp_path / "current")
    monkeypatch.setattr(climate_daily, "CA_OUT_DIR", tmp_path / "ca_new")
    climate_source._axes_of.cache_clear()
    lat = np.array([34.0, 34.1, 34.3], dtype="float32")
    lon = np.array([-120.0, -119.8], dtype="float32")
    land = np.array([[True, True], [True, False], [False, True]])
    yield tmp_path, lat, lon, land
    climate_source._axes_of.cache_clear()


def test_replaced_months_resolve_to_current_raw():
    for key in climate_source.REPLACED_MONTHS:
        year, month = int(key[:4]), int(key[5:])
        path, label = climate_source.source_for(year, month)
        assert label == "current_raw"
        assert path.name == f"ncdd-{year}{month:02d}-grd-scaled.nc"


def test_new_month_and_local_months():
    assert climate_source.source_for(2026, 9)[1] == "new_crop"
    for year, month in ((1951, 1), (2023, 6), (2023, 8), (2025, 12), (2026, 4)):
        path, label = climate_source.source_for(year, month)
        assert label == "local_crop"
        assert path.name == f"ca-ncdd-{year}{month:02d}-grd-scaled.nc"


def test_baseline_months_are_900_and_ordered():
    months = climate_source.baseline_months()
    assert len(months) == 900
    assert months[0] == (1951, 1) and months[-1] == (2025, 12)
    assert months == sorted(months)


def test_replacement_files_exist_and_match_directory():
    directory = climate_source.climate_daily.CURRENT_DIR
    if not directory.exists():
        pytest.skip("climate_current directory is missing")
    present = {p.name for p in directory.glob("ncdd-*-grd-scaled.nc")}
    expected = {f"ncdd-{k.replace('-', '')}-grd-scaled.nc" for k in climate_source.REPLACED_MONTHS}
    assert present == expected


def test_open_month_checks_exact_coordinates(synthetic):
    tmp_path, lat, lon, land = synthetic
    make_month(climate_daily.CA_DIR / "ca-ncdd-195101-grd-scaled.nc", 1951, 1, lat, lon, land)
    make_month(climate_daily.CA_DIR / "ca-ncdd-195102-grd-scaled.nc", 1951, 2, lat, lon, land)
    shifted = lat.copy()
    shifted[1] = np.float32(34.100002)
    make_month(climate_daily.CA_DIR / "ca-ncdd-195103-grd-scaled.nc", 1951, 3, shifted, lon, land)
    assert climate_source.open_month(1951, 2).dims == ("time", "lat", "lon")
    with pytest.raises(ValueError):
        climate_source.open_month(1951, 3)


def test_land_mask_and_nan_on_land(synthetic):
    tmp_path, lat, lon, land = synthetic
    make_month(climate_daily.CA_DIR / "ca-ncdd-195101-grd-scaled.nc", 1951, 1, lat, lon, land)
    data = climate_source.open_month(1951, 1)
    assert np.array_equal(climate_source.land_mask_from(data), land)
    assert climate_source.land_mask_from(data).sum() == 4


def test_climatology_cache_reused_and_atomic(synthetic):
    tmp_path, lat, lon, land = synthetic
    for month in (1, 2):
        make_month(climate_daily.CA_DIR / f"ca-ncdd-1951{month:02d}-grd-scaled.nc", 1951, month, lat, lon, land, fill=3.0 * month)
    months = [(1951, 1), (1951, 2)]
    cache = tmp_path / "out" / "clim.nc"
    first = climate_source.load_or_compute_climatology(land, path=cache, months=months)
    second = climate_source.load_or_compute_climatology(land, path=cache, months=months)
    assert not first["reused"] and second["reused"]
    assert first["n_days"] == 59 == second["n_days"]
    expected = (31 * 3.0 + 28 * 6.0) / 59
    assert np.allclose(first["clim"][land], expected)
    assert np.array_equal(first["clim"], second["clim"], equal_nan=True)
    assert first["units"] == "millimeter"
    assert not list(tmp_path.rglob("*.tmp"))
    forced = climate_source.load_or_compute_climatology(land, path=cache, months=months, force=True)
    assert not forced["reused"]


def test_nan_on_land_raises(synthetic):
    tmp_path, lat, lon, land = synthetic
    path = climate_daily.CA_DIR / "ca-ncdd-195101-grd-scaled.nc"
    make_month(path, 1951, 1, lat, lon, land)
    with xr.open_dataset(path) as ds:
        ds = ds.load()
    ds["prcp"].values[5, 0, 0] = np.nan
    path.unlink()
    ds.to_netcdf(path)
    with pytest.raises(climate_source.ClimatologyError):
        climate_source.accumulate_climatology([(1951, 1)], land, report_every=0)
