import ast
import builtins
import io
import json
import re
import socket
import subprocess
import sys
import tokenize

import numpy as np
import pandas as pd
import pytest

from componergy.daily import config
from componergy.daily.data import controls
from componergy.daily.models import heat_only, inference, residual_pool, simulate
from scripts.daily import run_early_link_check, run_residual_pool

NEW_FILES = (
    "src/componergy/daily/models/residual_pool.py",
    "src/componergy/daily/models/inference.py",
    "src/componergy/daily/models/simulate.py",
    "scripts/daily/run_residual_pool.py",
    "scripts/daily/run_simulation.py",
    "scripts/daily/run_early_link_check.py",
    "tests/daily/test_inference.py",
    "tests/daily/test_simulate.py",
)
OUTCOME_CODE = tuple(f"componergy.daily.{n}" for n in ("models.residual_pool", "models.heat_only", "data.outcomes", "data.caiso_fuel", "data.caiso_early", "data.eia930"))
DRYNESS_CODE = tuple(f"componergy.daily.{n}" for n in ("indices", "data.cdec", "data.wsihist", "data.climate_daily", "models.simulate", "models.inference"))


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("network use in a test")

    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)


def synthetic_inputs(tmp_path, monkeypatch, seed=1):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("1951-01-01", "2026-09-30", freq="D")
    heat = 22 + 9 * np.sin(2 * np.pi * (dates.dayofyear.to_numpy() - 110) / 365.25) + rng.normal(0, 3, len(dates))
    dry = pd.Series(rng.normal(0, 1, len(dates))).rolling(30, min_periods=1).mean().to_numpy() * 4
    night = 0.6 * heat + 4 + rng.normal(0, 1.5, len(dates))
    climate = pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "H1": heat, "H2": night, "D1": dry, "D5": 0.0})
    climate.to_csv(tmp_path / "indices.csv", index=False)
    prices = pd.Series(rng.uniform(2, 8, len(dates)), index=dates)
    control = controls.build_controls(prices, pd.date_range("2015-01-01", "2026-09-30", freq="D"))
    control.to_csv(tmp_path / "controls.csv", index=False)
    prices.rename_axis("date").rename(controls.PRICE_COLUMN).to_frame().to_csv(tmp_path / "henry_hub_daily.csv")
    season = dates[(dates.year >= 2018) & (dates.year <= 2025) & config.season_mask(dates)]
    hc = pd.Series(heat, index=dates).loc[season] - 29
    y = 9000 + 500 * hc + rng.normal(0, 400, len(season))
    y.iloc[40] = np.nan
    pd.DataFrame({"date": season.strftime("%Y-%m-%d"), "O5": y.to_numpy(), "O5_supply": y.to_numpy()}).to_csv(tmp_path / "outcomes.csv", index=False)
    monkeypatch.setattr(config, "INDICES_DAILY_PATH", tmp_path / "indices.csv")
    monkeypatch.setattr(config, "CONTROLS_DAILY_PATH", tmp_path / "controls.csv")
    monkeypatch.setattr(config, "DATA_PROCESSED", tmp_path)
    monkeypatch.setattr(config, "OUTCOMES_DAILY_PATH", tmp_path / "outcomes.csv")
    monkeypatch.setattr(config, "OUTCOMES_EARLY_PATH", tmp_path / "outcomes_early.csv")
    monkeypatch.setattr(config, "S3A_POOL_PATH", tmp_path / "pool.npz")
    monkeypatch.setattr(config, "S3A_POOL_LOG", tmp_path / "pool.json")
    monkeypatch.setattr(config, "S3B_POOL_PATHS", {name: tmp_path / f"s3b_pool_{name}.npz" for name in config.S3B_CANDIDATES})
    monkeypatch.setattr(config, "S3B_POOL_LOG", tmp_path / "s3b_pool.json")
    monkeypatch.setattr(config, "ensure_dirs", lambda: None)
    run_residual_pool.run()
    constants = simulate.climate_constants(simulate.load_climate())
    sample = climate[(dates.year >= 2018) & config.season_mask(dates)]
    monkeypatch.setattr(config, "S3A_K", simulate.contrast_factor(sample["H1"].to_numpy(), constants))
    monkeypatch.setattr(simulate, "BOOTSTRAP_DRAWS", 99)
    monkeypatch.setattr(simulate, "ORDERS", 99)


def test_simulation_never_reads_an_outcome_file(tmp_path, monkeypatch):
    synthetic_inputs(tmp_path, monkeypatch)
    forbidden = {str(config.OUTCOMES_DAILY_PATH), str(config.OUTCOMES_EARLY_PATH)}
    real_read, real_open, real_load, real_io_open = pd.read_csv, builtins.open, np.load, io.open

    def guard(original):
        def wrapped(source, *args, **kwargs):
            if str(source) in forbidden or "outcomes" in str(source):
                raise AssertionError(f"outcome file opened: {source}")
            return original(source, *args, **kwargs)

        return wrapped

    monkeypatch.setattr(pd, "read_csv", guard(real_read))
    monkeypatch.setattr(builtins, "open", guard(real_open))
    monkeypatch.setattr(io, "open", guard(real_io_open))
    monkeypatch.setattr(np, "load", guard(real_load))
    with pytest.raises(AssertionError):
        pd.read_csv(config.OUTCOMES_DAILY_PATH)
    tables, info = simulate.run(replicates=20)
    assert len(tables["results"]) and len(tables["x1"])
    assert info["long_record"]["rebuilt_control_days"] == 122 * 5


def test_simulation_modules_import_no_outcome_code():
    code = f"import sys, scripts.daily.run_simulation; print([m for m in sys.modules if m.startswith({OUTCOME_CODE!r})])"
    done = subprocess.run([sys.executable, "-c", code], cwd=config.REPO_ROOT, capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "[]"
    for name in NEW_FILES[1:3]:
        assert not [w for w in ("OUTCOMES", "CAISO", "EIA930") if w in (config.REPO_ROOT / name).read_text()], name


def test_residual_pool_imports_nothing_that_loads_dryness():
    code = f"import sys, scripts.daily.run_residual_pool; print([m for m in sys.modules if m.startswith({DRYNESS_CODE!r})])"
    done = subprocess.run([sys.executable, "-c", code], cwd=config.REPO_ROOT, capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "[]"
    for name in (NEW_FILES[0], NEW_FILES[3]):
        assert not [w for w in ("D1", "D5", "SCDHI", "CDEC", "simulate") if w in (config.REPO_ROOT / name).read_text()], name


def test_residual_pool_reads_only_date_and_h1_from_the_index_file(tmp_path, monkeypatch):
    synthetic_inputs(tmp_path, monkeypatch)
    real = pd.read_csv
    seen = []

    def spy(source, *args, **kwargs):
        columns = kwargs.get("usecols")
        if source == config.INDICES_DAILY_PATH and columns != ["date", "H1"]:
            raise AssertionError("dryness columns requested")
        seen.append((source, columns))
        return real(source, *args, **kwargs)

    real_open = builtins.open

    def refuse(source, *args, **kwargs):
        if re.search(r"cdec|indices_params|indices_rb|wsihist", str(source)):
            raise AssertionError(f"dryness file opened: {source}")
        return real_open(source, *args, **kwargs)

    monkeypatch.setattr(pd, "read_csv", spy)
    monkeypatch.setattr(builtins, "open", refuse)
    residual_pool.build()
    assert (config.INDICES_DAILY_PATH, ["date", "H1"]) in seen
    assert (config.OUTCOMES_DAILY_PATH, ["date", "O5"]) in seen
    assert {source for source, _ in seen} == {config.INDICES_DAILY_PATH, config.OUTCOMES_DAILY_PATH, config.CONTROLS_DAILY_PATH}


def test_the_pool_file_carries_no_year(tmp_path, monkeypatch):
    synthetic_inputs(tmp_path, monkeypatch)
    with np.load(config.S3A_POOL_PATH, allow_pickle=False) as stored:
        assert sorted(stored.files) == sorted([f"pool_{i}" for i in range(8)] + ["curve", "curve_coefficients", "heat_knots", "season_knots"])
        assert all(stored[name].dtype == np.float64 for name in stored.files)
        assert all(stored[f"pool_{i}"].shape == (122,) for i in range(8))
        assert sum(int(np.isnan(stored[f"pool_{i}"]).sum()) for i in range(8)) == 1
        assert stored["curve"].shape == (9 * 122,)


def test_the_pool_order_is_shuffled_and_level_and_slope_are_removed():
    days = residual_pool.season_days((2018, 2019, 2020, 2021))
    rng = np.random.default_rng(2)
    heat = pd.Series(rng.normal(30, 4, len(days)), index=days)
    residual = pd.Series(rng.normal(0, 100, len(days)) + 50 * heat * (days.year - 2019), index=days)
    out = residual_pool.within_summer(residual, heat)
    for year in (2018, 2019, 2020, 2021):
        inside = days.year == year
        assert out[inside].mean() == pytest.approx(0, abs=1e-8)
        assert np.polyfit(heat[inside], out[inside], 1)[0] == pytest.approx(0, abs=1e-8)
    series = residual_pool.anonymous_series(out, (2018, 2019, 2020, 2021))
    order = np.random.default_rng(42).permutation(4)
    assert all(np.array_equal(series[i], out[days.year == 2018 + order[i]].to_numpy()) for i in range(4))


def test_the_saved_curve_is_the_fit_without_drift_year_and_price(tmp_path, monkeypatch):
    synthetic_inputs(tmp_path, monkeypatch)
    heat = heat_only.load_heat()
    frame = heat_only.season_frame(heat, heat_only.load_controls(), residual_pool.load_outcome())
    rows, spec, beta, _ = residual_pool.fit(frame, residual_pool.baseline_median(heat))
    plain = rows.assign(year_centred=0.0, henry_hub_usd_mmbtu=0.0)
    x = heat_only.design(plain, heat_only.BASE_SHAPE, spec)
    x[:, 5] = 0.0
    assert residual_pool.curve(rows, residual_pool.curve_coefficients(beta), spec) == pytest.approx(x @ beta)
    pool = simulate.load_pool()
    data = simulate.load_data(config.S3A_YEARS, pool)
    table = simulate.load_controls(simulate.season_days(config.S3A_YEARS))[0].assign(H1=data["heat"])
    assert simulate.curve_values(table, pool) == pytest.approx(pool["curve"])


def test_same_seed_gives_identical_tables(tmp_path, monkeypatch):
    synthetic_inputs(tmp_path, monkeypatch)
    first = simulate.run(replicates=20)[0]
    second = simulate.run(replicates=20)[0]
    for name in first:
        pd.testing.assert_frame_equal(first[name], second[name], check_exact=True)


@pytest.mark.skipif(not config.INDICES_DAILY_PATH.exists(), reason="climate data not on disk")
def test_k_and_the_heat_constants_are_reproduced():
    climate = simulate.load_climate()
    constants = simulate.climate_constants(climate)
    for name, value in config.S3A_HEAT_CONSTANTS.items():
        assert constants[name] == pytest.approx(value, abs=0.001), name
    heat = climate.loc[simulate.season_days(config.S3A_YEARS), "H1"].to_numpy()
    assert simulate.contrast_factor(heat, constants) == pytest.approx(config.S3A_K, abs=config.S3A_K_TOLERANCE)


@pytest.mark.skipif(not config.CONTROLS_DAILY_PATH.exists(), reason="controls not on disk")
def test_rebuilt_controls_agree_with_the_stored_file():
    stored = pd.read_csv(config.CONTROLS_DAILY_PATH, parse_dates=["date"]).set_index("date")
    prices = controls.read_prices(config.DATA_PROCESSED / "henry_hub_daily.csv")
    rebuilt = controls.build_controls(prices, pd.DatetimeIndex(stored.index))
    for name in simulate.CONTROL_COLUMNS:
        assert np.allclose(rebuilt[name].to_numpy(), stored[name].to_numpy()), name


def pool_of(seed=3):
    rng = np.random.default_rng(seed)
    return {"series": [rng.normal(0, 100, 122) for _ in range(7)] + [rng.normal(0, 100, 121)]}


def test_residual_draws_are_circular_shifts_or_fourteen_day_blocks():
    pool = pool_of()
    draws = simulate.make_draws(pool, 9, 122, 300)
    whole = simulate.summer_residuals(pool, draws, 122)
    series, shift = draws["series"][0, 0], draws["shift"][0, 0]
    values = pool["series"][series]
    assert np.array_equal(whole[0, 0], values[(shift + np.arange(122)) % len(values)])
    blocks = simulate.block_residuals(pool, draws, 122)
    where = {value: (i, j) for i, s in enumerate(pool["series"]) for j, value in enumerate(s)}
    path = [where[v] for v in blocks[:, :, :].ravel()]
    lengths = np.array([len(s) for s in pool["series"]])
    follows = [b[0] == a[0] and b[1] == (a[1] + 1) % lengths[a[0]] for t, (a, b) in enumerate(zip(path, path[1:])) if (t + 1) % 122]
    assert 1 / (1 - np.mean(follows)) == pytest.approx(14, rel=0.05)


def test_scenario_slope_and_variance_changes():
    pool = pool_of()
    draws = simulate.make_draws(pool, 9, 122, 20000)
    base = simulate.slope_effects(simulate.BASE, draws)
    assert base.std() == pytest.approx(44, rel=0.02)
    heavy = simulate.slope_effects({**simulate.BASE, "heavy": True}, draws)
    assert heavy.std() == pytest.approx(44, rel=0.05) and np.abs(heavy).max() > np.abs(base).max()
    ar = simulate.slope_effects({**simulate.BASE, "ar": 0.5}, draws)
    assert ar.std() == pytest.approx(44, rel=0.02)
    assert np.corrcoef(ar[:, 3], ar[:, 4])[0, 1] == pytest.approx(0.5, abs=0.02)
    shifted = simulate.slope_effects({**simulate.BASE, "influential": True}, draws) - base
    assert np.all((np.abs(shifted) > 1).sum(axis=1) == 1)
    assert np.abs(shifted).sum(axis=1) == pytest.approx(np.full(20000, 132.0))
    heat = np.linspace(20, 40, 1000)
    factor = simulate.variance_factor(heat)
    assert factor[-1] / factor[0] == pytest.approx(1.3 / 0.8) and (factor**2).mean() == pytest.approx(1.0)


def result_table(method, size, coverage, powers, scenario="B0"):
    rows = [{"method": method, "scenario": scenario, "g_multiple": 0.0, "rejection": size, "coverage": coverage}]
    for multiple, power in powers.items():
        for sign in (-1.0, 1.0):
            rows.append({"method": method, "scenario": scenario, "g_multiple": sign * multiple, "rejection": power, "coverage": coverage})
    return rows


def test_qualification_ladder_and_mde_rules():
    powers = {0.5: 0.2, 1.0: 0.6, 2.0: 0.9}
    rows = result_table("I-4", 0.05, 0.95, powers)
    rows += result_table("I-1", 0.05, 0.95, {0.5: 0.3, 1.0: 0.605, 2.0: 0.9})
    rows += result_table("I-3", 0.05, 0.95, {0.5: 0.3, 1.0: 0.7, 2.0: 0.9})
    rows += result_table("I-5", 0.08, 0.95, {1.0: 0.99})
    rows += result_table("I-6", 0.05, 0.92, {1.0: 0.99})
    rows += result_table("I-4", 0.5, 0.5, {1.0: 0.9}, "W1")
    for method in ("I-2 (G-1)", "I-2 (BM df)"):
        rows += result_table(method, 0.02, 0.99, {1.0: 0.4})
    table = pd.DataFrame(rows)
    out = simulate.qualification(table).set_index("method")
    assert out["qualifies"].to_dict() == {"I-4": True, "I-1": True, "I-2 (G-1)": False, "I-2 (BM df)": False, "I-3": True, "I-6": False, "I-5": False}
    assert out.loc[["I-3", "I-4", "I-1"], "ladder_position"].tolist() == [1, 2, 3]
    assert out.loc["I-5", "fails"] == "B0 (size 8.0)" and out.loc["I-6", "fails"] == "B0 (coverage 92.0)"
    assert simulate.ladder({"I-1": 0.605, "I-4": 0.60}) == ["I-4", "I-1"]
    assert simulate.mde_multiple(simulate.power_curve(table, "I-4", "B0")) == pytest.approx(1 + 0.2 / 0.3)
    assert np.isnan(simulate.mde_multiple(simulate.power_curve(table, "I-2 (G-1)", "B0")))


def test_classification_shares():
    values = {
        "estimate": np.array([100.0, 900.0, -100.0, 0.0, 0.0]),
        "lo": np.array([50.0, 700.0, -200.0, -500.0, -900.0]),
        "hi": np.array([150.0, 1100.0, -50.0, 500.0, 900.0]),
        "drop": np.array([-1.0, 1.0, -1.0, 0.0, 0.0]),
        "reject": np.array([True, True, True, False, False]),
        "cover": np.ones(5, dtype=bool),
        "failed": np.zeros(5, dtype=bool),
    }
    out = simulate.summarise(values, 0.0, 1.0, None)
    assert (out["super_additive"], out["sub_additive"], out["additive"], out["inconclusive"]) == (0.4, 0.2, 0.2, 0.2)
    assert out["smaller_than_sesoi"] == 0.4 and out["sign_flip"] == 0.2


def test_the_link_shares_pool_both_years():
    index = pd.date_range("2016-06-01", periods=4, freq="h").append(pd.date_range("2017-06-01", periods=4, freq="h"))
    archive = pd.DataFrame({"thermal": 100.0, "imports": 200.0}, index=index)
    github = archive.copy()
    github.iloc[0, 0] = 102.0
    github.iloc[1, 0] = 101.0
    table = run_early_link_check.link_shares(archive, github).set_index("column")
    assert table.loc["thermal", "share_within_1_mw"] == 7 / 8 and table.loc["imports", "share_within_1_mw"] == 1.0
    assert table["common_hours"].tolist() == [8, 8]


def s3b_inputs(tmp_path, monkeypatch):
    synthetic_inputs(tmp_path, monkeypatch)
    run_residual_pool.run_s3b()


def s3b_data(candidate):
    pool = simulate.load_pool(config.S3B_POOL_PATHS[candidate])
    return pool, simulate.load_data(config.S3A_YEARS, pool, candidate)


@pytest.mark.parametrize("candidate", config.S3B_CANDIDATES)
def test_the_candidate_pool_reads_only_date_h1_and_h2_from_the_index_file(candidate, tmp_path, monkeypatch):
    synthetic_inputs(tmp_path, monkeypatch)
    real = pd.read_csv
    seen = []

    def spy(source, *args, **kwargs):
        seen.append((source, kwargs.get("usecols")))
        return real(source, *args, **kwargs)

    monkeypatch.setattr(pd, "read_csv", spy)
    residual_pool.build_s3b(candidate)
    columns = [used for source, used in seen if source == config.INDICES_DAILY_PATH]
    night = "night" in config.S3B_TERMS[candidate]
    assert columns == [["date", "H1", "H2"] if night else ["date", "H1"]]
    assert {source for source, _ in seen} == {config.INDICES_DAILY_PATH, config.OUTCOMES_DAILY_PATH, config.CONTROLS_DAILY_PATH}


def test_no_added_term_depends_on_dryness(tmp_path, monkeypatch):
    s3b_inputs(tmp_path, monkeypatch)
    before = s3b_data("C5")[1]
    table = pd.read_csv(config.INDICES_DAILY_PATH)
    table["D1"] = np.random.default_rng(9).normal(0, 5, len(table))
    table.to_csv(config.INDICES_DAILY_PATH, index=False)
    after = s3b_data("C5")[1]
    assert not np.allclose(before["d"], after["d"])
    assert list(before["extra"]) == list(after["extra"]) and len(before["extra"]) == 4 + 2 + 4 + 9
    for name, column in before["extra"].items():
        assert column == pytest.approx(after["extra"][name], rel=1e-12), name


def test_lags_on_the_first_two_days_of_june_use_the_days_of_may():
    days = pd.date_range("2018-05-01", "2018-06-30", freq="D")
    climate = pd.DataFrame({"H1": np.arange(len(days), dtype=float), "H2": -np.arange(len(days), dtype=float)}, index=days)
    wanted = pd.DatetimeIndex(["2018-06-01", "2018-06-02"])
    for module in (residual_pool, simulate):
        inputs = module.heat_inputs(climate, wanted, "C2")
        assert inputs["lag1"].tolist() == [climate.at["2018-05-31", "H1"], climate.at["2018-06-01", "H1"]]
        assert inputs["lag2"].tolist() == [climate.at["2018-05-30", "H1"], climate.at["2018-05-31", "H1"]]
        assert inputs["night"].tolist() == climate.loc[wanted, "H2"].tolist()


def test_pool_and_simulation_build_the_same_added_columns(tmp_path, monkeypatch):
    synthetic_inputs(tmp_path, monkeypatch)
    climate = simulate.load_climate()
    days = simulate.season_days(config.S3A_POOL_YEARS)
    table = simulate.load_controls(days)[0]
    season_knots = inference.spline_knots(table["day_of_year"], 4)
    groups = np.searchsorted(np.array(config.S3A_POOL_YEARS), days.year)
    inputs = residual_pool.heat_inputs(climate, days, "C5")
    knots = {name: heat_only.spline_knots(values, 2) for name, values in inputs.items()}
    first = {**residual_pool.spline_columns(inputs, knots), **residual_pool.calendar_columns(table, season_knots, "C5")}
    second = simulate.added_terms(climate, table, inference.natural_basis(table["day_of_year"], season_knots), groups, "C5")
    assert list(first) == list(second)
    for name in first:
        assert np.array_equal(first[name], second[name]), name


def test_c0_reproduces_the_s3a_pool_and_a_difference_stops(tmp_path, monkeypatch):
    s3b_inputs(tmp_path, monkeypatch)
    with np.load(config.S3A_POOL_PATH) as old, np.load(config.S3B_POOL_PATHS["C0"]) as new:
        assert set(new.files) == set(old.files) | {"tau", "drift", "summary"}
        for name in old.files:
            assert np.array_equal(old[name], new[name], equal_nan=True), name
    arrays = residual_pool.build_s3b("C1")[0]
    with pytest.raises(SystemExit):
        run_residual_pool.check_against_s3a(arrays)


def test_the_c0_slope_spread_and_drift_are_the_heat_only_ones(tmp_path, monkeypatch):
    s3b_inputs(tmp_path, monkeypatch)
    heat = heat_only.load_heat()
    frame = heat_only.season_frame(heat, heat_only.load_controls(), residual_pool.load_outcome())
    median = residual_pool.baseline_median(heat)
    reference = {"median": median, "p95": median + 5}
    estimates = {name: heat_only.base_estimates(frame.assign(O5_windEIA=frame["O5"], O5_supply=frame["O5"]), name, reference) for name in heat_only.DRIFT_OUTCOMES}
    table = heat_only.drift_table(frame.assign(O5_windEIA=frame["O5"], O5_supply=frame["O5"]), reference, estimates)
    with np.load(config.S3B_POOL_PATHS["C0"]) as stored:
        assert float(stored["tau"]) == pytest.approx(table["tau_slope_mw_per_c"].iloc[0], rel=1e-4)
        assert float(stored["drift"]) == pytest.approx(table["drift_s_mw_per_c_per_year"].iloc[0])


@pytest.mark.parametrize("candidate", config.S3B_CANDIDATES)
def test_curve_g_and_two_stage_under_each_candidate(candidate, tmp_path, monkeypatch):
    s3b_inputs(tmp_path, monkeypatch)
    pool, data = s3b_data(candidate)
    climate = simulate.load_climate()
    table = simulate.load_controls(simulate.season_days(config.S3A_YEARS))[0].assign(H1=data["heat"])
    assert simulate.curve_values(table, pool, climate, candidate) == pytest.approx(pool["curve"])

    groups, rng = data["groups"], np.random.default_rng(4)
    dummies = (groups[:, None] == np.arange(9)).astype(float)
    noise = simulate.make_noise(data, pool, simulate.make_draws(pool, 9, 122, 400), "B0", setup=simulate.chosen_setup(candidate, pool))
    slopes, kept, absorbed = simulate.two_stage_slopes(data)
    design = simulate.second_design(data)
    full = np.column_stack(
        [dummies, dummies * data["hc"][:, None], data["heat_basis"][:, 1:], data["weekday"], data["holiday"], data["season_basis"], data["d"], data["henry_hub"], *data["extra"].values()]
    )
    scale = np.sqrt((full**2).sum(axis=0))
    direct = (np.linalg.lstsq(full / scale, noise[:, 0], rcond=1e-9)[0] / scale)[9:18]
    assert slopes @ noise[:, 0] == pytest.approx(direct, rel=1e-6)
    out = inference.second_stage(slopes, design, noise, data["z"], [0.0])[0.0]
    beta = np.linalg.lstsq(design, direct, rcond=None)[0]
    se = np.sqrt(((direct - design @ beta) ** 2).sum() / 6 * np.linalg.inv(design.T @ design)[1, 1])
    assert (out["estimate"][0], out["lo"][0], out["hi"][0]) == pytest.approx((beta[1], *inference.t_bounds(beta[1], se, 6)), rel=1e-6)

    g = 50.0
    planted = out["estimate"] + 0.0
    moved = inference.second_stage(slopes, design, noise, data["z"], [g])[g]["estimate"]
    assert (moved - planted).mean() == pytest.approx(g, rel=0.15)
    assert planted.mean() == pytest.approx(0.0, abs=4 * planted.std(ddof=1) / np.sqrt(len(planted)) + 1.0)

    steady = np.array([data["d"][groups == y].mean() for y in range(9)])[groups]
    exact = {**data, "d": steady, "z": data["hc"] * steady}
    added = sum((rng.normal() * 100 / np.abs(column).max()) * column for column in data["extra"].values()) if data["extra"] else 0.0
    y = 100 + 3 * data["hc"] + data["heat_basis"] @ rng.normal(0, 100, 4) + data["season_basis"] @ rng.normal(0, 100, 4) + added + 7 * steady + g * exact["z"] + rng.normal(0, 500, 9)[groups]
    steady_slopes = simulate.two_stage_slopes(exact)[0]
    found = inference.second_stage(steady_slopes, simulate.second_design(exact), y[:, None], exact["z"], [0.0])[0.0]["estimate"]
    assert found[0] == pytest.approx(g, rel=1e-6)


def test_per_summer_trends_leave_two_terms_out_and_keep_the_jackknife_finite(tmp_path, monkeypatch):
    s3b_inputs(tmp_path, monkeypatch)
    pool, data = s3b_data("C5")
    x, column = simulate.pooled_design(data)
    base = simulate.pooled_design({**data, "extra": {}})[0]
    assert x.shape[1] == base.shape[1] + len(data["extra"]) - 2
    absorbed = simulate.two_stage_slopes(data)[2]
    assert len([name for name in absorbed if name.startswith("trend_")]) == 2
    assert np.isfinite(inference.jackknife_map(x, column, data["groups"])).all()
    entry = json.loads(config.S3B_POOL_LOG.read_text())["C5"]
    assert len(entry["terms_not_identified"]) == 2


def test_the_simplest_candidate_within_five_percent_is_chosen():
    scores = pd.DataFrame({"candidate": list(config.S3B_CANDIDATES), "score_mw": [120.0, 104.9, 106.0, 103.0, 100.0, 101.0]})
    out, chosen = simulate.choose(scores)
    assert chosen == "C1"
    assert out["within_tolerance"].tolist() == [False, True, False, True, True, True]
    assert out["chosen"].sum() == 1


def test_the_s3b_scenarios_follow_the_chosen_tau_and_drift():
    for drift in (10.0, -10.0):
        setup = simulate.chosen_setup("C4", {"tau": np.array(30.0), "drift": np.array(drift)})
        assert (setup["scenarios"]["T1"]["tau"], setup["scenarios"]["T2"]["tau"]) == (15.0, 60.0)
        assert (setup["scenarios"]["E1"]["step"], setup["scenarios"]["E2"]["step"]) == (80.0, -80.0)
        assert setup["base"]["drift"] == drift and setup["level_sd"] == 1573.0
        assert setup["names"] == tuple(simulate.SCENARIOS) and "I-2 (BM df)" not in setup["methods"]
    assert simulate.chosen_setup("C0", {"tau": np.array(30.0), "drift": np.array(1.0)})["names"] == ("B0", "T1", "T2")
    assert simulate.SCENARIOS["E1"]["step"] == 124.0 and simulate.BASE["tau"] == 44.0


def test_the_calibration_error_is_the_leave_one_summer_out_one(tmp_path, monkeypatch):
    s3b_inputs(tmp_path, monkeypatch)
    pool = simulate.load_pool(config.S3B_POOL_PATHS["C0"])
    data = simulate.load_data(config.S3A_POOL_YEARS, pool)
    draws = simulate.make_draws(pool, 8, 122, 1)
    y = simulate.make_noise(data, pool, draws, "B0", setup=simulate.chosen_setup("C0", pool))[:, 0]
    x = np.column_stack([np.ones(len(y)), data["heat_basis"], data["hc"] * data["year"], data["weekday"], data["holiday"], data["season_basis"], data["year"], data["henry_hub"]])
    error = heat_only.jackknife(lambda keep: np.linalg.lstsq(x[keep], y[keep], rcond=None)[0][5], data["groups"])[1]
    monkeypatch.setattr(config, "S3B_REAL_DRIFT_SE", float(error) * 1.001)
    table = simulate.calibration(pool, 1)
    assert table.loc[0, "synthetic_median_se"] == pytest.approx(float(error))
    assert table.loc[0, "percentile_of_real"] == 100.0


def test_s3b_simulation_never_reads_an_outcome_file(tmp_path, monkeypatch):
    s3b_inputs(tmp_path, monkeypatch)
    real_read, real_open, real_load = pd.read_csv, builtins.open, np.load

    def guard(original):
        def wrapped(source, *args, **kwargs):
            if "outcomes" in str(source):
                raise AssertionError(f"outcome file opened: {source}")
            return original(source, *args, **kwargs)

        return wrapped

    monkeypatch.setattr(pd, "read_csv", guard(real_read))
    monkeypatch.setattr(builtins, "open", guard(real_open))
    monkeypatch.setattr(io, "open", guard(io.open))
    monkeypatch.setattr(np, "load", guard(real_load))
    first = simulate.run_s3b(replicates=20)[0]
    second = simulate.run_s3b(replicates=20)[0]
    assert sorted(first) == ["calibration", "mde", "qualification", "results", "scores", "x1"]
    for name in first:
        pd.testing.assert_frame_equal(first[name], second[name], check_exact=True)
    assert "I-2 (BM df)" not in set(first["results"]["method"])
    assert set(first["x1"]["method"]) == {"I-4"} and set(first["x1"]["scenario"]) == {"B0", "E1", "E2"}


def test_no_comments_or_docstrings():
    for name in NEW_FILES:
        text = (config.REPO_ROOT / name).read_text(encoding="utf-8")
        tokens = tokenize.generate_tokens(io.StringIO(text).readline)
        assert not [t for t in tokens if t.type == tokenize.COMMENT], name
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                assert ast.get_docstring(node) is None, name
