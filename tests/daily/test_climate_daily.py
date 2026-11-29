import numpy as np
import pandas as pd
import pytest
import xarray as xr

from componergy.daily.data import climate_daily

REF_LAT = np.array([34.0, 34.5, 35.0], dtype="float32")
REF_LON = np.array([-120.0, -119.5], dtype="float32")
RAW_LAT = np.arange(33.0, 36.01, 0.5, dtype="float32")
RAW_LON = np.arange(-121.0, -118.49, 0.5, dtype="float32")
VARS = ("tmax", "tmin", "prcp", "tavg")


def make_dataset(lat, lon, days, fill=1.0):
    times = pd.DatetimeIndex(days)
    shape = (len(times), len(lat), len(lon))
    data = {v: (("time", "lat", "lon"), np.full(shape, fill, dtype="float64")) for v in VARS}
    return xr.Dataset(data, coords={"time": times, "lat": lat, "lon": lon})


def write(ds, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(path)
    return path


@pytest.fixture
def layout(tmp_path, monkeypatch):
    raw_dir = tmp_path / "raw"
    ca_dir = tmp_path / "ca"
    reference = write(make_dataset(REF_LAT, REF_LON, pd.date_range("2024-01-01", periods=31)), ca_dir / "ca-ncdd-202401-grd-scaled.nc")
    monkeypatch.setattr(climate_daily, "RAW_DIR", raw_dir)
    monkeypatch.setattr(climate_daily, "CA_DIR", ca_dir)
    monkeypatch.setattr(climate_daily, "REFERENCE_CA", reference)
    monkeypatch.setattr(climate_daily, "COMPLETENESS_PATH", tmp_path / "completeness.csv")
    monkeypatch.setattr(climate_daily, "CA_OUT_DIR", tmp_path / "ca_out")
    climate_daily._load_reference.cache_clear()
    yield tmp_path
    climate_daily._load_reference.cache_clear()


def add_month(layout, yyyymm, days, ca_days=None):
    raw = make_dataset(RAW_LAT, RAW_LON, days)
    write(raw, climate_daily.RAW_DIR / f"ncdd-{yyyymm}-grd-scaled.nc")
    ca_days = days if ca_days is None else ca_days
    ca = make_dataset(REF_LAT, REF_LON, ca_days)
    ca["tmax"] = ca["tmax"].where(ca["lon"] == REF_LON[0])
    write(ca, climate_daily.CA_DIR / f"ca-ncdd-{yyyymm}-grd-scaled.nc")


def test_list_local_months_sorted_and_filtered(layout):
    add_month(layout, "202402", pd.date_range("2024-02-01", periods=29))
    add_month(layout, "202401", pd.date_range("2024-01-01", periods=31))
    (climate_daily.RAW_DIR / "ncdd-202402-grd-prelim.nc").write_bytes(b"")
    assert climate_daily.list_local_months() == ["202401", "202402"]


def test_completeness_flags_month_with_missing_day(layout):
    add_month(layout, "202401", pd.date_range("2024-01-01", periods=31))
    days = pd.date_range("2024-02-01", periods=29).delete(9)
    add_month(layout, "202402", days)
    df = climate_daily.audit_completeness().set_index("yyyymm")
    assert df.loc["202401", "n_days"] == 31
    assert df.loc["202401", "expected_days"] == 31
    assert bool(df.loc["202401", "ca_file_ok"])
    assert bool(df.loc["202401", "raw_time_ok"])
    assert df.loc["202402", "n_days"] == 28
    assert df.loc["202402", "expected_days"] == 29
    assert not bool(df.loc["202402", "ca_file_ok"])
    assert not bool(df.loc["202402", "raw_time_ok"])
    assert climate_daily.COMPLETENESS_PATH.exists()


def test_completeness_flags_duplicate_day_with_correct_length(layout):
    days = pd.date_range("2024-02-01", periods=29).delete(9).append(pd.DatetimeIndex(["2024-02-01"]))
    add_month(layout, "202402", days)
    df = climate_daily.audit_completeness().set_index("yyyymm")
    assert df.loc["202402", "n_days"] == df.loc["202402", "expected_days"]
    assert not bool(df.loc["202402", "raw_time_ok"])


def test_completeness_reports_nan_fraction_over_land_cells(layout):
    add_month(layout, "202401", pd.date_range("2024-01-01", periods=31))
    df = climate_daily.audit_completeness().set_index("yyyymm")
    assert df.loc["202401", "nan_frac_tmin"] == 0.0
    assert df.loc["202401", "nan_frac_prcp"] == 0.0
    assert df.loc["202401", "nan_frac_tmax"] == 0.0


def test_completeness_flags_month_missing_from_ca(layout):
    write(
        make_dataset(RAW_LAT, RAW_LON, pd.date_range("2024-03-01", periods=31)),
        climate_daily.RAW_DIR / "ncdd-202403-grd-scaled.nc",
    )
    df = climate_daily.audit_completeness().set_index("yyyymm")
    assert not bool(df.loc["202403", "ca_file_ok"])
    assert np.isnan(df.loc["202403", "nan_frac_tmax"])


def test_crop_to_ca_selects_reference_cells(layout):
    days = pd.date_range("2024-02-01", periods=29)
    raw = make_dataset(RAW_LAT, RAW_LON, days)
    raw["tmax"] = raw["tmax"] * 0 + xr.DataArray(
        np.add.outer(RAW_LAT.astype("float64"), RAW_LON.astype("float64") / 1000.0), dims=("lat", "lon")
    )
    path = write(raw, climate_daily.RAW_DIR / "ncdd-202402-grd-scaled.nc")
    out = climate_daily.crop_to_ca(path)
    assert out == climate_daily.CA_OUT_DIR / "ca-ncdd-202402-grd-scaled.nc"
    with xr.open_dataset(out) as ca:
        assert np.allclose(ca["lat"].values, REF_LAT, atol=1e-5)
        assert np.allclose(ca["lon"].values, REF_LON, atol=1e-5)
        assert ca["tmax"].dims == ("time", "lat", "lon")
        assert ca.sizes["time"] == 29
        expected = np.add.outer(REF_LAT.astype("float64"), REF_LON.astype("float64") / 1000.0)
        assert np.allclose(ca["tmax"].isel(time=0).values, expected, atol=0.01)
    assert not list(climate_daily.CA_OUT_DIR.glob("*.tmp"))


def test_crop_to_ca_without_write_returns_dataset(layout):
    path = write(
        make_dataset(RAW_LAT, RAW_LON, pd.date_range("2024-02-01", periods=29)),
        climate_daily.RAW_DIR / "ncdd-202402-grd-scaled.nc",
    )
    ds = climate_daily.crop_to_ca(path, write=False)
    assert ds["tmax"].shape == (29, 3, 2)
    assert not climate_daily.CA_OUT_DIR.exists()


def test_crop_to_ca_raises_when_coordinates_do_not_match(layout):
    shifted = write(
        make_dataset(RAW_LAT + 0.1, RAW_LON, pd.date_range("2024-02-01", periods=29)),
        climate_daily.RAW_DIR / "ncdd-202402-grd-scaled.nc",
    )
    with pytest.raises(AssertionError):
        climate_daily.crop_to_ca(shifted)
    assert not climate_daily.CA_OUT_DIR.exists()


def test_compare_staleness_equal_and_older_server():
    equal, newer = climate_daily.compare_staleness(
        100, 100, "Mon, 01 Jan 2024 00:00:00 GMT", "2026-09-09T12:00:00+00:00"
    )
    assert equal
    assert not newer


def test_compare_staleness_flags_unequal_sizes():
    equal, newer = climate_daily.compare_staleness(
        100, 101, "Mon, 01 Jan 2024 00:00:00 GMT", "2026-09-09T12:00:00+00:00"
    )
    assert not equal
    assert not newer


def test_compare_staleness_flags_newer_server_date():
    equal, newer = climate_daily.compare_staleness(
        100, 100, "Tue, 10 Nov 2026 08:00:00 GMT", "2026-09-09T12:00:00+00:00"
    )
    assert equal
    assert newer


def test_compare_staleness_handles_missing_server_values():
    equal, newer = climate_daily.compare_staleness(100, None, None, "2026-09-09T12:00:00+00:00")
    assert not equal
    assert not newer


def test_flagged_months_selects_unequal_or_newer():
    df = pd.DataFrame(
        {
            "yyyymm": ["202401", "202402", "202403"],
            "bytes_equal": [True, False, True],
            "server_newer": [False, False, True],
        }
    )
    assert climate_daily.flagged_months(df)["yyyymm"].tolist() == ["202402", "202403"]


def test_revision_scope():
    assert climate_daily._in_revision_scope("201506")
    assert climate_daily._in_revision_scope("202509")
    assert climate_daily._in_revision_scope("202601")
    assert not climate_daily._in_revision_scope("201505")
    assert not climate_daily._in_revision_scope("202410")
    assert not climate_daily._in_revision_scope("201406")


def test_compare_revision_counts_differences(layout):
    days = pd.date_range("2024-02-01", periods=29)
    local = make_dataset(REF_LAT, REF_LON, days)
    current = make_dataset(REF_LAT, REF_LON, days)
    current["tmax"].values[3, 1, 0] += 0.5
    current["prcp"].values[5, 0, 1] += 0.005
    row = climate_daily.compare_revision("202402", current, local)
    assert row["max_abs_diff_tmax"] == pytest.approx(0.5)
    assert row["n_cell_days_gt_tmax"] == 1
    assert row["n_cells_gt_tmax"] == 1
    assert row["n_days_gt_tmax"] == 1
    assert row["n_cell_days_gt_prcp"] == 0
    assert row["max_abs_diff_prcp"] == pytest.approx(0.005)
