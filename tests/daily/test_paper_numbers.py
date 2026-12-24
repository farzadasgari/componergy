import json

import numpy as np
import pandas as pd
import pytest

from componergy.daily import config
from componergy.daily.models import main_results, paper_numbers
from scripts.daily import run_paper_figures, run_paper_numbers, run_summer_2026

NEEDED = (config.V26_OUTCOMES_PATH, config.V26_HOURLY_PATH, config.CAISO_HOURLY_PATH, config.OUTCOMES_EARLY_PATH)
real = pytest.mark.skipif(not all(path.exists() for path in NEEDED), reason="the daily products are not on disk")
stored = pytest.mark.skipif(not config.P1_LOG.exists(), reason="the paper tables are not on disk")
grids = pytest.mark.skipif(not config.P1_TREND_CSV.exists(), reason="the earlier figure tables are not on disk")


@pytest.fixture(scope="module")
def data():
    frame, _, levels = run_summer_2026.combined_frame()
    return frame, paper_numbers.load_hours(), levels


def read(name):
    return pd.read_csv(config.P1_TABLE_PATHS[name])


def unit(kind="NG", mover="GT", start=(2010, 1), end=(None, None), area="CISO", status="OP", mw=100.0, plant=1, state="CA"):
    return {
        "Plant Code": plant,
        "Plant Name": f"plant {plant}",
        "State": state,
        "Generator ID": "1",
        "Technology": "",
        "Prime Mover": mover,
        "Energy Source 1": kind,
        "Nameplate Capacity (MW)": mw,
        "Status": status,
        "Operating Month": start[1],
        "Operating Year": start[0],
        "Retirement Month": end[1],
        "Retirement Year": end[0],
        "Latitude": 35.0,
        "Longitude": -119.0,
        "Balancing Authority Code": area,
    }


def fleet(*units):
    return paper_numbers.classify_fleet(pd.DataFrame(units))


def test_a_unit_counts_until_the_month_it_retires():
    table = fleet(unit(end=(2019, 1)), unit(end=(2018, 12), plant=2), unit(start=(2019, 1), plant=3), unit(start=(2018, 12), plant=4))
    assert sorted(paper_numbers.installed(table, 2018)["plant_code"]) == [1, 4]


def test_only_gas_and_batteries_are_kept():
    table = fleet(unit(), unit("MWH", "BA", plant=2), unit("SUN", "PV", plant=3), unit("DFO", "IC", plant=4))
    assert dict(zip(table["plant_code"], table["kind"])) == {1: "gas", 2: "batteries"}


def test_fleet_totals_keep_other_areas_out_and_list_units_with_none():
    units = fleet(unit(mw=100.0), unit(mw=50.0, plant=2, area="LDWP"), unit(mw=30.0, plant=3, area=None, end=(2020, 6)), unit(mw=20.0, plant=4, state="NV"))
    plants, totals, orphans = paper_numbers.fleet_numbers(units)
    gas = totals[totals["kind"] == "gas"].set_index("year")
    assert gas.loc[2018, ["mw", "in_california_mw", "out_of_state_mw", "no_area_mw"]].tolist() == [120.0, 100.0, 20.0, 30.0]
    assert gas.loc[2021, "no_area_mw"] == 0.0
    assert orphans["plant_code"].tolist() == [3]
    assert orphans["end"].tolist() == ["2020-06"]
    assert set(plants["plant_code"]) == {1, 4}


def test_battery_days_separate_charging_and_the_clock():
    hours = pd.DataFrame({"date": pd.Timestamp("2024-06-01"), "hour": range(24), "batteries": 0.0})
    hours.loc[[3, 10, 14, 18, 19, 22], "batteries"] = [10.0, -100.0, 5.0, 40.0, 60.0, 20.0]
    day = paper_numbers.battery_days(hours).iloc[0]
    assert day["discharge_mwh"] == 135.0
    assert day["charging_mwh"] == 100.0
    assert day["discharge_before_19_mwh"] == 55.0
    assert day["discharge_from_19_mwh"] == 80.0
    assert day["discharge_before_noon_mwh"] == 10.0
    assert day["discharge_noon_to_19_mwh"] == 45.0
    assert day["discharge_17_to_19_mwh"] == 40.0
    assert day["largest_hour_mw"] == 60.0


def test_a_day_with_a_missing_hour_is_left_out():
    hours = pd.DataFrame({"date": np.repeat(pd.to_datetime(["2024-06-01", "2024-06-02"]), 24), "hour": list(range(24)) * 2, "batteries": 1.0})
    hours.loc[5, "batteries"] = np.nan
    assert paper_numbers.battery_days(hours).index.tolist() == [pd.Timestamp("2024-06-02")]


def test_single_break_finds_a_planted_step():
    days = pd.date_range("2026-06-01", periods=60, freq="D")
    values = pd.Series(np.where(np.arange(60) < 25, 1.0, 0.8), index=days)
    found = paper_numbers.single_break(values)
    assert found["first_day_after"] == "2026-06-26"
    assert found["variance_explained"] == pytest.approx(1.0)


@pytest.mark.parametrize("era", ["linear", "step"])
def test_long_second_stage_recovers_planted_terms(era):
    years = np.array(config.S3A_LONG_YEARS)
    rng = np.random.default_rng(1)
    summers = pd.DataFrame({"dryness": rng.normal(size=len(years)), "year": years - 2020.0}, index=years)
    time = summers["year"].to_numpy() if era == "linear" else (years >= config.R1_STEP_YEAR).astype(float)
    slopes = 500 + 40 * summers["dryness"].to_numpy() + 7 * time + 90 * (years >= 2018)
    beta, error, df = paper_numbers.long_second_stage(slopes, years, summers, era)
    assert np.allclose(beta, [500, 40, 7, 90])
    assert df == len(years) - 4
    assert np.allclose(error, 0, atol=1e-8)


@real
def test_levels_differ_by_the_main_contrast(data):
    frame, _, levels = data
    table = paper_numbers.fitted_levels(frame, "O2", levels, draws=5)
    expected = main_results.fit(frame, "O2", levels)["contrasts"]
    assert np.allclose(table["contrast_mw"], expected, atol=1e-6)
    assert np.allclose(table["hot_mw"] - table["typical_mw"], expected, atol=1e-6)
    assert np.allclose(table["hot_over_typical"], table["hot_mw"] / table["typical_mw"])


@real
def test_fitted_levels_average_to_the_observed_mean(data):
    frame, _, levels = data
    rows = frame[frame["O2"].notna()]
    stage = main_results.first_stage(rows, levels)
    fitted = stage["x"] @ main_results.coefficient_map(stage["x"]) @ rows["O2"].to_numpy(dtype=float)
    years = rows.index.year
    assert np.allclose(pd.Series(fitted, years).groupby(level=0).mean(), rows["O2"].groupby(years).mean(), atol=1e-6)


@real
def test_need_split_is_exact_and_matches_the_main_table(data):
    frame, hours, levels = data
    table = paper_numbers.need_split(frame, hours, levels).set_index("part")
    years = [str(year) for year in config.V26_YEARS]
    parts = table.drop(index=["need", "sum_of_parts", "gap"])
    assert np.allclose(parts[years].sum(), table.loc["need", years].astype(float), atol=0.01)
    assert np.allclose(table.loc["need", years].astype(float), main_results.fit(frame, "O5", levels)["contrasts"], atol=1e-6)


@real
def test_hourly_sources_sum_to_demand_and_average_to_t1(data):
    frame, hours, levels = data
    table, rows = paper_numbers.hourly_contrasts(frame, hours, levels, draws=3)
    assert max(paper_numbers.hourly_sum_gap(table).values()) < 0.01
    check = paper_numbers.evening_check(table, rows, frame, levels)
    assert check["gap_same_days_mw"].abs().max() < 1e-6
    assert set(table["hour"]) == set(range(24))
    assert set(table["year"]) == set(config.V26_YEARS)


@real
def test_threshold_table_repeats_t1_at_p95(data):
    frame, _, levels = data
    climate = main_results.load_climate(config.HOLDOUT_YEAR)
    table = paper_numbers.threshold_numbers(frame, levels, climate)
    row = table[(table["outcome"] == "O2") & (table["hot_state"] == "p95")].iloc[0]
    assert row["mean_mw"] == pytest.approx(main_results.fit(frame, "O2", levels)["contrasts"].mean())
    assert table["hot_c"].is_monotonic_increasing


@real
def test_long_frame_uses_the_early_record_only_before_2018(data):
    frame, _, _ = data
    long = paper_numbers.long_frame(frame)
    early = main_results.read_dated(config.OUTCOMES_EARLY_PATH, ("R_early",))["R_early"]
    assert long.loc["2017-07-04", "O5"] == early.loc["2017-07-04"]
    assert long.loc["2018-07-04", "O5"] == frame.loc["2018-07-04", "O5"]
    assert long.index.year.min() == 2010


@real
def test_fitted_lines_pass_through_the_two_levels(data):
    frame, _, levels = data
    lines = paper_numbers.fitted_lines(frame, levels, points=400)
    table = paper_numbers.fitted_levels(frame, "O2", levels, draws=2).set_index("year")
    part = lines[(lines["outcome"] == "O2") & (lines["year"] == 2026)]
    assert np.interp(config.R1_HOT_C, part["h1_c"], part["fitted_mw"]) == pytest.approx(table.loc[2026, "hot_mw"], abs=2)
    assert np.interp(config.R1_CENTRE_C, part["h1_c"], part["fitted_mw"]) == pytest.approx(table.loc[2026, "typical_mw"], abs=2)


@real
def test_need_surface_carries_the_average_dryness_effect(data):
    frame, _, levels = data
    surface = paper_numbers.need_surface(frame).pivot(index="d1", columns="h1_c", values="need_mw")
    rows = frame[frame["O5"].notna()]
    effect = main_results.dryness_effect(rows, "O5", 1.0, False, False)
    step = (surface.iloc[-1] - surface.iloc[0]) / (surface.index[-1] - surface.index[0])
    assert np.allclose(step, effect, atol=0.01)


@stored
def test_stored_tables_match_the_log():
    log = json.loads(config.P1_LOG.read_text(encoding="utf-8"))
    for path in config.P1_TABLE_PATHS.values():
        assert run_paper_numbers.run_main_results.sha256_of(path) == log["table_sha256"][path.name]


@stored
def test_stored_coverage_lists_every_summer():
    table = read("n7_coverage")
    assert table["year"].tolist() == list(config.V26_YEARS)
    assert (table["clock_shift"] == 0).all()


@stored
def test_stack_edges_add_up_to_demand():
    table = read("f1_day_means")
    part = table[(table["year"] == 2026) & (table["state"] == "hot")]
    values = run_paper_figures.group_sources(part, "mean_mw")
    net = values[list(run_paper_figures.STACK)].sum(axis=1)
    assert np.allclose(net, values["demand"], atol=0.01)
    bands = run_paper_figures.stack_bands(values)
    top = max(bands, key=lambda band: band["high"].max())["high"]
    bottom = min(bands, key=lambda band: band["low"].min())["low"]
    assert np.allclose(top + bottom, values["demand"], atol=0.01)


@grids
def test_dryness_trend_is_the_reversed_index():
    raw = pd.read_csv(config.P1_TREND_CSV)
    grid = run_paper_figures.trend_grid("SAPEI", -1)
    land = raw["SAPEI_q_value"].notna()
    assert np.nansum(grid["value"]) == pytest.approx(-raw.loc[land, "SAPEI_slope_per_decade"].sum())
    assert np.isfinite(grid["value"]).sum() == land.sum()


@grids
def test_regional_map_values_are_unchanged():
    raw = pd.read_csv(config.P1_REGIONAL_CSV).set_index(["Event", "Region"])["Delta_pct"]
    regions = run_paper_figures.regional_values()
    for event in run_paper_figures.EVENTS:
        assert regions[event].to_dict() == raw[event].to_dict()
