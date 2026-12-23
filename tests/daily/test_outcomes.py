import ast
import inspect
import io
import socket
import subprocess
import sys
import tokenize

import numpy as np
import pandas as pd
import pytest

from componergy.daily import config
from componergy.daily.data import caiso_fuel, controls, outcomes
from scripts.daily import run_outcomes

SOURCES = [
    config.REPO_ROOT / "src" / "componergy" / "daily" / "data" / "outcomes.py",
    config.REPO_ROOT / "src" / "componergy" / "daily" / "data" / "controls.py",
    config.REPO_ROOT / "scripts" / "daily" / "run_outcomes.py",
]
CLIMATE_WORDS = ("climate", "temp", "tmax", "tmin", "prcp", "precip", "heat", "dry", "spi", "sapei", "scdhi", "storage", "reservoir", "index", "indices", "weather")


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("network use in a test")

    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)


def hours_of(*days):
    return pd.DatetimeIndex(np.concatenate([caiso_fuel.utc_hours_of(pd.Timestamp(d).date()).to_numpy() for d in days]))


def clock_hours(index):
    return pd.Series(outcomes.local_clock(index)[1].astype(float), index=index)


def test_evening_window_is_the_five_hours_starting_17_to_21():
    days = pd.DatetimeIndex(["2024-07-01"])
    series = clock_hours(hours_of("2024-07-01"))
    assert outcomes.EVENING_HOURS == (17, 18, 19, 20, 21)
    assert outcomes.evening_mean(series, days).iloc[0] == 19.0
    assert series.index[series.to_numpy() == 17.0][0] == pd.Timestamp("2024-07-02 01:00")


def test_dst_days_keep_a_five_hour_evening():
    days = pd.DatetimeIndex(["2024-03-10", "2024-11-03"])
    series = clock_hours(hours_of("2024-03-10", "2024-11-03"))
    assert outcomes.day_length(days).tolist() == [23, 25]
    assert outcomes.evening_mean(series, days).tolist() == [19.0, 19.0]
    ones = pd.Series(1.0, index=series.index)
    assert outcomes.daily_complete(ones, days, "sum").tolist() == [23.0, 25.0]


def test_an_evening_needs_all_five_hours():
    days = pd.DatetimeIndex(["2024-07-01", "2024-07-02"])
    series = clock_hours(hours_of("2024-07-01", "2024-07-02"))
    hour19 = series.index[series.to_numpy() == 19.0]
    blank = series.copy()
    blank[hour19[0]] = np.nan
    assert np.isnan(outcomes.evening_mean(blank, days).iloc[0]) and outcomes.evening_mean(blank, days).iloc[1] == 19.0
    assert np.isnan(outcomes.evening_mean(series.drop(hour19[0]), days).iloc[0])
    assert np.isnan(outcomes.daily_complete(series.drop(series.index[0]), days, "max").iloc[0])
    assert outcomes.daily_complete(series, days, "max").tolist() == [23.0, 23.0]


def synthetic_sources():
    index = hours_of("2024-07-01", "2024-07-02", "2024-07-03")
    rng = np.random.default_rng(0)
    caiso = pd.DataFrame(index=index)
    for name in ("wind", "small_hydro", "large_hydro", "coal", "natural_gas", "batteries", "imports"):
        caiso[name] = rng.uniform(100, 5000, index.size).round(3)
    caiso["r_caiso_mw"] = rng.uniform(5000, 20000, index.size).round(3)
    caiso["closure_caiso_mw"] = caiso["r_caiso_mw"] - caiso[["natural_gas", "coal", "imports", "batteries"]].sum(axis=1)
    wind = caiso["wind"] - 100.0
    evening = np.isin(outcomes.local_clock(index)[1], outcomes.EVENING_HOURS)
    wind[index[evening][5]] = np.nan
    return {
        "caiso": caiso,
        "demand": pd.Series(rng.uniform(2e4, 4e4, index.size), index=index),
        "eia_demand": pd.Series(rng.uniform(2e4, 4e4, index.size), index=index),
        "eia_wind": wind,
        "forecast_error": pd.Series(5.0, index=index),
    }


def test_outcomes_identity_coverage_and_reasons():
    days = pd.DatetimeIndex(["2024-07-01", "2024-07-02", "2024-07-03", "2024-07-04"])
    sources = synthetic_sources()
    table, reasons = outcomes.build_outcomes(days=days, **sources)
    identity = outcomes.identity_check(table)
    assert identity["days"] == 3 and identity["max_abs_residual_mw"] < 1e-9
    caiso = sources["caiso"]
    evening = caiso[(outcomes.local_clock(caiso.index)[0] == days[0]) & np.isin(outcomes.local_clock(caiso.index)[1], outcomes.EVENING_HOURS)]
    assert table["O5"].iloc[0] == pytest.approx(evening["r_caiso_mw"].mean())
    assert table["O2"].iloc[0] == pytest.approx((evening["r_caiso_mw"] - evening["imports"] - evening["batteries"]).mean())
    assert table["O2_reported"].iloc[0] == pytest.approx((evening["natural_gas"] + evening["coal"]).mean())
    assert table["O5"].iloc[0] - table["O5_windEIA"].iloc[0] == pytest.approx(-100.0)
    assert np.isnan(table["O5_windEIA"].iloc[1]) and reasons["O5_windEIA"].iloc[1] == "second_source_blank"
    assert reasons["O5"].tolist() == ["", "", "", "no_source_data"]
    coverage = outcomes.coverage_table(table, reasons)
    row = coverage[coverage["outcome"] == "O5_windEIA"].iloc[0]
    assert (row["jjas_days"], row["days_with_value"], row["no_source_data"], row["second_source_blank"]) == (4, 2, 1, 1)
    supply = outcomes.supply_identity_check(table)
    assert supply["days_parts"] == 3 and supply["days_closure"] == 3
    assert supply["max_abs_residual_parts_mw"] < 1e-9 and supply["max_abs_residual_closure_mw"] < 1e-9
    assert table["O5_supply"].iloc[0] == pytest.approx((evening["natural_gas"] + evening["coal"] + evening["imports"] + evening["batteries"]).mean())
    assert table["O5_supply"].iloc[0] == pytest.approx(table["O5"].iloc[0] - evening["closure_caiso_mw"].mean())
    assert np.isnan(table["O5_supply"].iloc[3]) and reasons["O5_supply"].iloc[3] == "no_source_data"


def test_sources_past_the_lock_date_are_refused():
    series = pd.Series(1.0, index=hours_of("2026-01-01"))
    with pytest.raises(ValueError):
        outcomes.evening_mean(series, pd.DatetimeIndex(["2025-12-31"]))


def test_restamping_periods():
    table = pd.DataFrame(
        {"series": ["fuel (correlation)", "fuel (correlation)", "demand (correlation)"], "shift": [-1, 1, 0], "first_day": ["2018-07-01", "2023-11-01", "2018-06-01"]}
    )
    periods = outcomes.periods_from_table(table, "fuel (correlation)")
    assert [p["shift"] for p in periods] == [-1, 1]
    index = pd.DatetimeIndex(["2023-10-31 12:00", "2023-11-01 12:00", "2017-01-01 12:00"])
    date = pd.Series(index.normalize(), index=index)
    moved = outcomes.restamp(pd.Series([1.0, 2.0, 3.0], index=index), date, periods)
    assert moved.to_dict() == {
        pd.Timestamp("2017-01-01 13:00"): 3.0,
        pd.Timestamp("2023-10-31 13:00"): 1.0,
        pd.Timestamp("2023-11-01 11:00"): 2.0,
    }
    with pytest.raises(ValueError):
        outcomes.periods_from_table(table, "interchange (correlation)")


def write_demand_file(folder, day, blank_hour=None):
    lines = ["Time,Day ahead forecast,Hour ahead forecast,Current demand"]
    for minute in range(0, 1440, 5):
        hour = minute // 60
        wiggle = (minute % 60) - 27.5
        actual = "" if hour == blank_hour else f"{1000 + hour + wiggle}"
        lines.append(f"{hour:02d}:{minute % 60:02d},{900 + 2 * hour + 2 * wiggle},1,{actual}")
    lines.append("00:00,999999,1,999999")
    (folder / "todays_outlook").mkdir(parents=True, exist_ok=True)
    (folder / "todays_outlook" / f"{day:%Y%m%d}_demand.csv").write_text("\n".join(lines) + "\n")


def test_forecast_error_from_a_demand_file_with_a_trailing_midnight_row(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CAISO_RAW_DIR", tmp_path)
    days = pd.DatetimeIndex(["2024-07-01", "2024-07-02", "2024-07-03"])
    write_demand_file(tmp_path, days[0])
    write_demand_file(tmp_path, days[1], blank_hour=19)
    table, files = outcomes.demand_forecast_hourly(days)
    assert len(files) == 2 and len(table) == 48
    first = table.loc[outcomes.local_clock(table.index)[0] == days[0]]
    assert first["demand"].tolist() == pytest.approx([1000.0 + h for h in range(24)])
    assert first["forecast"].tolist() == pytest.approx([900.0 + 2 * h for h in range(24)])
    evening = outcomes.evening_mean(table["demand"] - table["forecast"], days)
    assert evening.iloc[0] == pytest.approx(np.mean([100 - h for h in range(17, 22)]))
    assert np.isnan(evening.iloc[1]) and np.isnan(evening.iloc[2])


def hourly_random(start, hours, seed):
    index = pd.date_range(start, periods=hours, freq="h")
    return pd.Series(np.random.default_rng(seed).normal(size=hours).cumsum(), index=index)


def test_clock_check_by_year():
    demand = pd.concat([hourly_random("2020-07-01 12:00", 500, 1), hourly_random("2021-07-01 12:00", 500, 2)])
    aligned = outcomes.clock_check(demand, demand + 0.01)
    assert sorted(aligned) == [2020, 2021] and [aligned[y]["best_shift"] for y in (2020, 2021)] == [0, 0]
    assert sorted(aligned[2020]["r"]) == [-2, -1, 0, 1, 2]
    outcomes.require_shared_clock(aligned, (2020, 2021))
    late = demand.copy()
    second = demand.index.year == 2021
    late[second] = demand[second].shift(1)
    off = outcomes.clock_check(demand, late)
    assert off[2020]["best_shift"] == 0 and off[2021]["best_shift"] == -1
    with pytest.raises(caiso_fuel.Stop):
        outcomes.require_shared_clock(off, (2020, 2021))
    with pytest.raises(caiso_fuel.Stop):
        outcomes.require_shared_clock(aligned, (2020, 2021, 2022))


def test_only_the_two_new_columns_may_change(tmp_path):
    old = tmp_path / "outcomes_daily.csv"
    old.write_text("date,O5,fcst_err_evening\n2024-07-01,1.5,2.0\n")
    assert run_outcomes.altered_columns(old, "date,O5,fcst_err_evening,O5_supply\n2024-07-01,1.5,9.0,3.0\n") == []
    assert run_outcomes.altered_columns(old, "date,O5,fcst_err_evening\n2024-07-01,1.50,2.0\n") == ["O5"]
    assert run_outcomes.altered_columns(old, "date,fcst_err_evening\n2024-07-01,2.0\n") == ["O5"]


def test_gas_carry_forward_and_gap_flag():
    prices = pd.Series([2.0, 3.0, np.nan, 4.0, 5.0], index=pd.to_datetime(["2024-07-01", "2024-07-05", "2024-07-06", "2024-07-11", "2024-07-12"]))
    dates = pd.date_range("2024-07-01", "2024-07-13")
    price, carried = controls.carry_forward(prices, dates)
    assert price.tolist() == [2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 4, 5, 5]
    assert carried.tolist() == [0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 0, 0, 1]
    flags = controls.long_gap_flags(carried)
    assert flags.tolist() == [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0]
    table = controls.build_controls(prices, dates)
    report = controls.season_gap_report(table)
    assert (report["carried_gaps"], report["longest_days"]) == (3, 5)
    assert report["gaps_over_4_days"] == [{"first_day": "2024-07-06", "days": 5}]
    with pytest.raises(ValueError):
        controls.carry_forward(prices, pd.date_range("2024-06-30", "2024-07-02"))


def test_calendar_controls():
    dates = pd.date_range("2024-07-03", "2024-07-05")
    table = controls.build_controls(pd.Series([2.0], index=pd.to_datetime(["2024-07-01"])), dates)
    assert table["ca_holiday"].tolist() == [0, 1, 0]
    assert table["day_of_week"].tolist() == [2, 3, 4]
    assert table["day_of_year"].tolist() == [185, 186, 187]
    assert table["year_centred"].tolist() == [4, 4, 4]


def test_no_outcome_function_accepts_a_climate_input():
    for _, function in inspect.getmembers(outcomes, inspect.isfunction):
        if function.__module__ != outcomes.__name__:
            continue
        for name in inspect.signature(function).parameters:
            assert not [w for w in CLIMATE_WORDS if w in name.lower()], (function.__name__, name)
    code = "import sys, scripts.daily.run_outcomes; print([m for m in sys.modules if m.startswith(('componergy.daily.indices.', 'componergy.daily.data.climate'))])"
    done = subprocess.run([sys.executable, "-c", code], cwd=config.REPO_ROOT, capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "[]"


def test_no_comments_or_docstrings():
    for path in SOURCES + [config.REPO_ROOT / "tests" / "daily" / "test_outcomes.py"]:
        text = path.read_text(encoding="utf-8")
        tokens = tokenize.generate_tokens(io.StringIO(text).readline)
        assert not [t for t in tokens if t.type == tokenize.COMMENT], path
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                assert ast.get_docstring(node) is None, path
