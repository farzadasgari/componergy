import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from componergy.daily import config, figure_data, plotting, supplement_source
from componergy.daily.models import main_results, paper_numbers
from scripts.daily import run_paper_figures, run_summer_2026, run_supplement_figures

NEEDED = (config.V26_OUTCOMES_PATH, config.V26_HOURLY_PATH, config.CAISO_HOURLY_PATH, config.P1_LOG, config.P1_TREND_CSV)
real = pytest.mark.skipif(not all(path.exists() for path in NEEDED), reason="the daily products are not on disk")
stored = pytest.mark.skipif(not config.F1_SOURCE_DIR.exists(), reason="the source data are not on disk")
robust = pytest.mark.skipif(not config.F1_ROBUSTNESS_PATH.exists(), reason="the robustness table is not on disk")
SOURCES = ("gas", "imports", "batteries")
ROUNDING = 1e-6
SLACK = 0.01


@pytest.fixture(scope="module")
def frame():
    return run_summer_2026.combined_frame()[0]


@pytest.fixture(scope="module", params=config.F1_FIGURE_NAMES)
def page(request, frame):
    with plotting.styled():
        if request.param in run_paper_figures.FIGURES:
            drawn = run_paper_figures.draw(request.param, frame)
        else:
            drawn = run_supplement_figures.FIGURES[request.param]()
        yield drawn
    plt.close(drawn.figure)


def source(name, **options):
    return pd.read_csv(config.F1_SOURCE_DIR / f"{name}.csv", **options)


def p1(name):
    return pd.read_csv(config.P1_TABLE_PATHS[name])


def test_every_figure_has_a_caption():
    captions = run_paper_figures.captions()
    assert tuple(captions) == config.F1_FIGURE_NAMES
    assert all(captions.values())
    assert {*run_paper_figures.FIGURES, *run_supplement_figures.FIGURES} == set(captions)


@real
def test_figures_have_no_titles_and_no_small_text(page):
    assert page.figure.get_suptitle() == ""
    for axis in page.figure.axes:
        assert [axis.get_title(loc=side) for side in ("left", "center", "right")] == ["", "", ""]
    texts = plotting.visible_texts(page.figure)
    assert texts
    assert min(text.get_fontsize() for text in texts) >= plotting.SMALL


@real
def test_figures_fit_the_page(page):
    width, height = page.figure.get_size_inches() / plotting.MM
    assert width == pytest.approx(plotting.WIDTH)
    assert height <= plotting.MAX_HEIGHT
    page.figure.canvas.draw()
    drawn = page.figure.get_tightbbox()
    assert drawn.x0 >= -SLACK and drawn.x1 <= width * plotting.MM + SLACK
    assert drawn.y0 >= -SLACK and drawn.y1 <= height * plotting.MM + SLACK


def test_neighbours_in_the_stack_differ_in_lightness():
    levels = [plotting.lightness(plotting.COLORS[name]) for name in plotting.STACK]
    assert set(plotting.STACK) == set(plotting.COLORS)
    assert np.abs(np.diff(levels)).min() >= 8


def test_lightness_of_black_white_and_grey():
    assert plotting.lightness("#000000") == pytest.approx(0)
    assert plotting.lightness("#FFFFFF") == pytest.approx(100)
    assert plotting.lightness("#777777") == pytest.approx(50.0, abs=0.1)


def test_cut_map_keeps_white_at_the_centre_and_equal_steps():
    short = plotting.cut(plotting.ANOM, -1, 4)
    assert short(0.2) == pytest.approx((1, 1, 1, 1), abs=0.02)
    assert short(1.0) == pytest.approx(plotting.ANOM(1.0), abs=0.02)
    assert short(0.0) == pytest.approx(plotting.ANOM(0.375), abs=0.02)


def test_a_missing_member_leaves_its_group_empty():
    names = ["demand", *paper_numbers.NON_GAS, "gas", "imports", "batteries"]
    part = pd.DataFrame([{"hour": hour, "source": name, "mean_mw": 100.0} for hour in (17, 18) for name in names])
    part.loc[(part["hour"] == 18) & (part["source"] == "biogas"), "mean_mw"] = np.nan
    values = figure_data.group_sources(part, "mean_mw")
    assert values.loc[17, "steady"] == 100.0 * len(paper_numbers.STEADY)
    assert np.isnan(values.loc[18, "steady"])
    assert values.drop(columns="steady").notna().all(axis=None)


@real
def test_a_missing_reading_never_becomes_zero(frame):
    hours = paper_numbers.load_hours().set_index(["date", "hour"]).sort_index()
    table = figure_data.fig2(frame)[""].set_index(["date", "hour"]).sort_index()
    complete = hours[["demand", "imports", "batteries", *paper_numbers.NON_GAS]].notna().all(axis=1)
    assert (~complete).any()
    assert table["gas_mw"].notna().equals(complete.reindex(table.index, fill_value=False))
    for name in ("imports", "batteries"):
        pd.testing.assert_series_equal(table[f"{name}_mw"], hours[name].reindex(table.index), check_names=False)
    evening = hours[hours.index.get_level_values("hour").isin(paper_numbers.EVENING)]
    whole = evening[["demand", *paper_numbers.NON_GAS, *paper_numbers.REPORTED_REST]].notna().all(axis=1).groupby(level="date").all()
    days, _ = figure_data.coverage(frame)
    empty = days.index[days["closure_mw"].isna()]
    assert empty.equals(whole.index[~whole])
    assert [day.strftime("%Y-%m-%d") for day in empty] == ["2018-09-22", "2026-08-21"]
    for part in figure_data.supply(config.V26_YEARS):
        assert part.drop(columns="days").notna().all(axis=None)


@real
@stored
def test_missing_hours_are_empty_in_the_source_data(frame):
    table, built = source("fig2"), figure_data.fig2(frame)[""]
    for name in SOURCES:
        assert np.array_equal(table[f"{name}_mw"].isna(), built[f"{name}_mw"].isna())


@real
def test_missing_hours_are_drawn_in_grey(frame):
    grey = plotting.to_rgb(plotting.COLORS["steady"])
    built = figure_data.fig2(frame)[""]
    with plotting.styled():
        drawn = run_paper_figures.draw("fig2_nine_summers_by_hour", frame)
        panels = [axis for axis in drawn.figure.axes if axis.get_ylabel() == "Hour of day"]
        for name, axis in zip(SOURCES, panels, strict=True):
            mesh = axis.collections[-1]
            cells = mesh.get_array().compressed()
            assert len(cells) == built[f"{name}_mw"].isna().sum()
            assert np.allclose(mesh.cmap(mesh.norm(cells))[:, :3], grey)
    plt.close(drawn.figure)


@real
def test_closure_medians_are_those_of_the_coverage_table(frame):
    days, table = figure_data.coverage(frame)
    found = days.groupby("summer")["closure_mw"].median()
    assert found.to_dict() == pytest.approx(table.set_index("year")["median_closure_mw"].to_dict(), abs=1e-3)


@stored
def test_one_file_and_one_line_for_every_panel():
    names = {path.stem for path in config.F1_SOURCE_DIR.glob("*.csv")}
    text = (config.F1_SOURCE_DIR / "README.md").read_text(encoding="utf-8")
    assert names == {*figure_data.NOTES, *supplement_source.NOTES} == set(re.findall(r"^- `(\w+)\.csv`", text, flags=re.MULTILINE))
    for name in names:
        assert not any("county" in column.lower() for column in source(name, nrows=0).columns)


@real
@stored
def test_trend_and_fleet_totals_equal_their_tables():
    raw = pd.read_csv(config.P1_TREND_CSV)
    for name, index, column, sign in (("fig1_a", "STI", "warming_per_decade_standardized", 1), ("fig1_b", "SAPEI", "drying_per_decade_standardized", -1)):
        land = raw[raw[f"{index}_q_value"].notna()]
        table = source(name)
        assert len(table) == len(land)
        assert table[column].sum() == pytest.approx(sign * land[f"{index}_slope_per_decade"].sum(), abs=ROUNDING * len(land))
    fleet = p1("n9_fleet").query("state == 'CA'")
    for name, year in (("fig1_c", config.P1_FLEET_YEARS[0]), ("fig1_d", config.P1_FLEET_YEARS[-1])):
        found = source(name).groupby("source")["capacity_mw"].sum()
        expected = fleet[fleet["year"] == year].groupby("kind")["mw"].sum()
        assert found.to_dict() == pytest.approx(expected.to_dict(), abs=0.01)


@real
@stored
def test_heat_record_and_hot_days_equal_the_climate_table():
    climate = main_results.load_climate(config.HOLDOUT_YEAR)["H1"]
    climate = climate[config.season_mask(climate.index)]
    table, days = source("fig1_e"), source("fig1_f").set_index("summer")["hot_days"]
    assert table["daily_maximum_c"].sum() == pytest.approx(climate.sum(), abs=ROUNDING * len(climate))
    expected = (climate >= config.R1_HOT_C).groupby(climate.index.year).sum()
    assert days.to_dict() == expected.to_dict()


@real
@stored
def test_hourly_totals_equal_the_hourly_tables(frame):
    table, hours = source("fig2"), paper_numbers.load_hours()
    assert len(table) == 24 * len(frame)
    for name in SOURCES:
        assert table[f"{name}_mw"].count() == hours[name].count()
        assert table[f"{name}_mw"].sum() == pytest.approx(hours[name].sum(), abs=0.5)


@real
@stored
def test_supply_totals_equal_the_day_means_and_the_contrasts():
    means, contrasts = p1("f1_day_means"), p1("n8_hours")
    for letter in "abcdefghi":
        table = source(f"fig3_{letter}")
        year, state = table["summer"].iloc[0], table["state"].iloc[0]
        if state == "added":
            part = contrasts[contrasts["year"] == year].set_index("source")["contrast_mw"]
        else:
            part = means[(means["year"] == year) & (means["state"] == state)].set_index("source")["mean_mw"]
        parts = [f"{name}_mw" for name in plotting.STACK]
        members = [member for name in plotting.STACK for member in figure_data.MEMBERS.get(name, (name,))]
        assert table["demand_mw"].sum() == pytest.approx(part.loc["demand"].sum(), abs=0.01)
        assert table[parts].to_numpy().sum() == pytest.approx(part.loc[members].sum(), abs=0.01)


@real
@stored
def test_evening_totals_equal_the_outcomes(frame):
    for letter, outcome, column in (("a", "O5", "need_mw"), ("b", "O2", "gas_mw"), ("c", "O6", "batteries_mw")):
        evenings = source(f"fig4_{letter}").query("kind == 'evening'")[column]
        assert len(evenings) == frame[outcome].count()
        assert evenings.sum() == pytest.approx(frame[outcome].sum(), abs=0.01)
    need = source("fig6_c").query("kind == 'evening'")["need_mw"]
    assert need.sum() == pytest.approx(frame["O5"].sum(), abs=0.01)


@real
@stored
def test_heat_changes_equal_their_tables():
    hours, levels = p1("n8_hours"), p1("n1_levels")
    for (hourly, evening), name in zip(("ad", "be", "cf"), SOURCES):
        assert source(f"fig5_{hourly}")[f"{name}_change_mw"].sum() == pytest.approx(hours.loc[hours["source"] == name, "contrast_mw"].sum(), abs=0.01)
        rows = source(f"fig5_{evening}").iloc[:-1]
        part = levels[levels["outcome"] == figure_data.SOURCE_OUTCOME[name]]
        assert rows["change_mw"].sum() == pytest.approx(part["contrast_mw"].sum(), abs=0.01)
        assert rows["low_mw"].sum() == pytest.approx(part["contrast_mw_low"].sum(), abs=0.01)
        assert rows["high_mw"].sum() == pytest.approx(part["contrast_mw_high"].sum(), abs=0.01)


@real
@stored
def test_map_totals_equal_the_grids():
    grids = p1("f4_grids")
    for name, column, raw in (("fig6_a", "difference_from_normal_c", "tmax_anomaly_c"), ("fig6_b", "percent_of_normal", "prcp_percent")):
        assert source(name)[column].sum() == pytest.approx(grids[raw].sum(), abs=ROUNDING * len(grids))


@robust
@pytest.mark.parametrize("path, keys, column", [(config.F1_ROBUSTNESS_PATH, ["variant"], "mean"), (config.F1_ROBUSTNESS_SUMMERS_PATH, ["variant", "year"], "contrast")])
def test_need_equals_gas_plus_imports_plus_batteries(path, keys, column):
    wide = pd.read_csv(path).pivot(index=keys, columns="outcome", values=column)
    assert np.allclose(wide["O5"], wide["O2"] + wide["O4"] + wide["O6"], atol=main_results.IDENTITY_LIMIT_MW)


@robust
def test_claims_follow_the_reading_rule():
    table = pd.read_csv(config.F1_ROBUSTNESS_PATH).set_index(["variant", "outcome"])
    for variant in table.index.unique("variant"):
        rows = table.loc[variant]
        assert rows["ratio"].iloc[0] == pytest.approx(rows.loc["O2", "mean"] / rows.loc["O5", "mean"])
        assert rows.loc["O2", "pass"] == ("pass" if rows["ratio"].iloc[0] >= config.F1_MIN_RATIO else "fail")
