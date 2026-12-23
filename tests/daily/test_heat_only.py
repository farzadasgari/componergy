import ast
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
import statsmodels.api as sm

from componergy.daily import config
from componergy.daily.models import heat_only
from scripts.daily import run_design_support, run_heat_only

SOURCES = [
    config.REPO_ROOT / "src" / "componergy" / "daily" / "models" / "heat_only.py",
    config.REPO_ROOT / "scripts" / "daily" / "run_design_support.py",
    config.REPO_ROOT / "scripts" / "daily" / "run_heat_only.py",
]
OUTCOME_MODULES = tuple(f"componergy.daily.data.{n}" for n in ("outcomes", "caiso_fuel", "eia930", "controls", "gasprice", "eia860"))
OFFSETS = np.array([1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0])


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("network use in a test")

    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)


def heat_record(seed=1):
    dates = pd.date_range("1951-01-01", "2025-12-31", freq="D")
    seasonal = 22 + 10 * np.sin(2 * np.pi * (dates.dayofyear.to_numpy() - 110) / 365.25)
    return pd.Series(seasonal + np.random.default_rng(seed).normal(0, 3, len(dates)), index=dates, name="H1")


def control_frame(dates, seed=2):
    return pd.DataFrame(
        {
            "day_of_week": dates.dayofweek,
            "ca_holiday": ((dates.month == 9) & (dates.day <= 7) & (dates.dayofweek == 0)).astype(int) + ((dates.month == 7) & (dates.day == 4)).astype(int),
            "day_of_year": dates.dayofyear,
            "year_centred": dates.year - 2020,
            "henry_hub_usd_mmbtu": np.random.default_rng(seed).uniform(2, 8, len(dates)),
        },
        index=pd.DatetimeIndex(dates, name="date"),
    )


def season_sample():
    heat = heat_record()
    days = heat.index[(heat.index.year >= 2018) & config.season_mask(heat.index)]
    frame = control_frame(days).assign(H1=heat.loc[days])
    p95 = np.quantile(heat[config.season_mask(heat.index)], 0.95)
    return frame, heat_only.heat_reference(heat, p95)


def linear_outcome(frame, reference, slope=500.0, drift=20.0):
    hc = frame["H1"] - reference["median"]
    return 9000 + slope * hc + drift * hc * frame["year_centred"] + 300 * frame["ca_holiday"] - 400 * (frame["day_of_week"] >= 5) + 30 * frame["year_centred"] + 100 * frame["henry_hub_usd_mmbtu"]


def noise(size, sd, seed):
    return np.random.default_rng(seed).normal(0, sd, size)


def with_outcomes(frame, series):
    out = frame.copy()
    for name in heat_only.CONTRAST_OUTCOMES:
        out[name] = series
    out[heat_only.ERROR_COLUMN] = 100.0
    return out


def test_natural_spline_is_linear_outside_the_boundary_knots():
    knots = heat_only.spline_knots(np.linspace(0, 10, 101), 4)
    assert len(knots) == 5 and heat_only.natural_basis([1.0, 2.0], knots).shape == (2, 4)
    for start in (-6.0, 11.0):
        basis = heat_only.natural_basis([start, start + 1, start + 2], knots)
        assert np.allclose(basis[2] - 2 * basis[1] + basis[0], 0, atol=1e-10)


def test_part_c_reads_only_date_and_h1_from_the_index_file(tmp_path, monkeypatch):
    path = tmp_path / "indices_daily.csv"
    path.write_text("date,H1,D1,D5,SCDHI,P_D,WB_D\n2024-07-02,31.0,1,2,3,4,5\n2024-07-01,30.0,1,2,3,4,5\n")
    monkeypatch.setattr(config, "INDICES_DAILY_PATH", path)
    seen = []
    original = pd.read_csv

    def spy(source, *args, **kwargs):
        seen.append((source, kwargs.get("usecols")))
        return original(source, *args, **kwargs)

    monkeypatch.setattr(pd, "read_csv", spy)
    heat = heat_only.load_heat()
    assert seen == [(path, ["date", "H1"])]
    assert heat.name == "H1" and heat.tolist() == [30.0, 31.0]
    assert SOURCES[0].read_text().count("INDICES_DAILY_PATH") == 1
    assert SOURCES[0].read_text().count("read_csv(config.INDICES_DAILY_PATH") == 1


def test_part_c_does_not_load_the_demand_peak_outcomes():
    assert not {"O1", "O1_eia"} & set(heat_only.LOADED_OUTCOMES)


def test_outcomes_after_the_lock_date_are_refused():
    heat = heat_record()
    days = pd.DatetimeIndex(["2025-09-30", "2026-06-01"])
    with pytest.raises(ValueError):
        heat_only.season_frame(heat, control_frame(days), pd.DataFrame({"O5": [1.0, 2.0]}, index=days))


def test_part_b_imports_no_outcome_code():
    code = f"import sys, scripts.daily.run_design_support; print([m for m in sys.modules if m.startswith({OUTCOME_MODULES!r}) or m.startswith('componergy.daily.models')])"
    done = subprocess.run([sys.executable, "-c", code], cwd=config.REPO_ROOT, capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "[]"
    text = SOURCES[1].read_text()
    assert not [w for w in ("OUTCOMES", "CONTROLS", "CAISO", "EIA930", "outcome") if w in text]


def test_design_support_counts_and_leverage():
    dates = pd.date_range("2018-01-01", "2026-09-30", freq="D")
    rng = np.random.default_rng(3)
    frame = pd.DataFrame({"H1": rng.normal(30, 4, len(dates)), "D1": rng.normal(0, 1, len(dates)), "D5": rng.normal(0, 1, len(dates))}, index=dates)
    tables = run_design_support.build(frame, {"H1_p95": 36.0, "D1_p90": 1.0, "D5_p90": 1.0})
    d1 = tables["D1"].set_index("year")
    season = frame[(frame.index.year == 2020) & config.season_mask(frame.index)]
    assert d1.loc[2020, "days_with_values"] == 122
    assert d1.loc[2020, "mean_D1"] == pytest.approx(season["D1"].mean())
    assert d1.loc[2020, "days_both"] == ((season["H1"] >= 36) & (season["D1"] >= 1)).sum()
    assert d1["leverage_2018_2026"].sum() == pytest.approx(2.0)
    assert d1["leverage_2018_2025"].sum() == pytest.approx(2.0)
    assert d1["leverage_after_trend_2018_2026"].sum() == pytest.approx(1.0)
    assert np.isnan(d1.loc[2026, "leverage_2018_2025"])
    assert tables["D5"]["year"].tolist() == list(range(2018, 2026))
    fit = run_design_support.trend_fit([1, 2, 3, 4], [1.0, 2.0, 2.0, 3.0])
    assert fit["r2"] == pytest.approx(0.9) and fit["variance_inflation"] == pytest.approx(10.0)


def test_jackknife_matches_the_standard_error_of_a_mean():
    groups = np.repeat(np.arange(8), 10)
    values = np.random.default_rng(4).normal(size=80) + groups
    full, error, count = heat_only.jackknife(lambda keep: values[keep].mean(), groups)
    means = values.reshape(8, 10).mean(axis=1)
    assert count == 8 and full == pytest.approx(values.mean())
    assert error == pytest.approx(means.std(ddof=1) / np.sqrt(8))


def test_u3_and_u4_recover_a_linear_heat_effect_and_drift():
    frame, reference = season_sample()
    frame = frame.assign(O5=linear_outcome(frame, reference))
    fit = heat_only.base_estimates(frame, "O5", reference)
    assert fit["estimate"][0] == pytest.approx(500 * (reference["p95"] - reference["median"]), rel=1e-8)
    assert fit["estimate"][1] == pytest.approx(20.0, rel=1e-8)
    assert fit["summers"] == 8 and np.all(fit["se"] < 1e-5)


def test_u3_recovers_a_curved_heat_effect():
    frame, reference = season_sample()
    spec = heat_only.make_spec(frame.assign(O5=0.0), reference["median"])
    beta = np.array([3000.0, -900.0, 1500.0, 700.0])
    frame = frame.assign(O5=heat_only.heat_columns(frame["H1"], "spline4", spec) @ beta + noise(len(frame), 1.0, 5))
    fit = heat_only.base_estimates(frame, "O5", reference)
    ends = heat_only.heat_columns([reference["median"], reference["p95"]], "spline4", spec)
    assert fit["estimate"][0] == pytest.approx((ends[1] - ends[0]) @ beta, abs=2.0)


def test_u2_prefers_the_hinge_when_the_truth_has_a_kink():
    frame, reference = season_sample()
    hc = frame["H1"] - reference["median"]
    frame = frame.assign(O5=800 * np.maximum(hc, 0) + noise(len(frame), 100.0, 6))
    table = heat_only.shape_table(frame, reference).set_index("heat_term")
    assert table.loc["hinge", "loso_rmse_mw"] == pytest.approx(100.0, rel=0.1)
    assert table.loc["hinge", "loso_rmse_mw"] <= table["loso_rmse_mw"].min() + 1e-9
    assert table.loc["linear", "gain_over_spline4"] < -0.02 and table.loc["spline4", "gain_over_spline4"] == 0.0


def simulated_groups(groups, size, sd_intercept, sd_slope, sd_noise, seed):
    rng = np.random.default_rng(seed)
    labels = np.repeat(np.arange(groups), size)
    h = rng.normal(0, 4, groups * size)
    a = rng.normal(0, sd_intercept, groups)[labels]
    b = rng.normal(0, sd_slope, groups)[labels]
    y = 5000 + 300 * h + a + b * h + rng.normal(0, sd_noise, groups * size)
    x = np.column_stack([np.ones_like(h), h])
    return y, x, labels


def test_reml_recovers_the_slope_spread_and_agrees_with_statsmodels():
    y, x, labels = simulated_groups(60, 80, 200.0, 40.0, 300.0, 7)
    fit = heat_only.reml(y, x, x, labels)
    assert fit["sd"][1] == pytest.approx(40.0, rel=0.25)
    assert fit["sd"][0] == pytest.approx(200.0, rel=0.25)
    assert fit["residual_sd"] == pytest.approx(300.0, rel=0.05)
    other = sm.MixedLM(y, x, groups=labels, exog_re=x).fit(reml=True, method=["lbfgs"])
    assert fit["sd"] == pytest.approx(np.sqrt(np.diag(np.asarray(other.cov_re))), rel=0.01)


def test_u5_recovers_autocorrelation_spread_by_heat_and_summer_offsets():
    frame, reference = season_sample()
    rng = np.random.default_rng(8)
    errors = []
    for _ in range(8):
        e = np.zeros(122)
        e[0] = rng.normal(0, 100)
        for t in range(1, 122):
            e[t] = 0.6 * e[t - 1] + rng.normal(0, 80)
        errors.append(e)
    frame = frame.assign(O5=linear_outcome(frame, reference) + np.concatenate(errors))
    values, lags = heat_only.noise_tables(frame, reference)
    assert lags["lag_days"].tolist() == list(range(1, 15))
    assert lags["correlation"].iloc[0] == pytest.approx(0.6, abs=0.07)
    assert lags["pairs"].iloc[0] == 8 * 121 and lags["pairs"].iloc[13] == 8 * 108
    assert values.set_index("quantity").loc["residual sd", "value_mw"] == pytest.approx(100.0, rel=0.1)
    third = np.searchsorted(np.quantile(frame["H1"], [1 / 3, 2 / 3]), frame["H1"], side="left")
    offsets = 200 * OFFSETS[frame.index.year - 2018]
    shifted = frame.assign(O5=linear_outcome(frame, reference) + offsets + noise(len(frame), 1.0, 9) * np.array([30.0, 60.0, 90.0])[third])
    values = heat_only.noise_tables(shifted, reference)[0].set_index("quantity")["value_mw"]
    assert values["between-summer sd of residual means"] == pytest.approx(200 * np.sqrt(8 / 7), rel=0.05)
    pure = frame.assign(O5=linear_outcome(frame, reference) + noise(len(frame), 1.0, 9) * np.array([30.0, 60.0, 90.0])[third])
    values = heat_only.noise_tables(pure, reference)[0].set_index("quantity")["value_mw"]
    for label, sd in zip(("lower", "middle", "upper"), (30.0, 60.0, 90.0)):
        assert values[f"residual sd, {label} third of H1"] == pytest.approx(sd, rel=0.15)


def test_u6_recovers_the_pooled_slope_with_summer_intercepts():
    frame, reference = season_sample()
    year = frame.index.year - 2018
    hc = frame["H1"] - reference["median"]
    slopes = 40 + 15 * OFFSETS[year]
    difference = 500 * OFFSETS[year] + slopes * hc + noise(len(frame), 20.0, 10)
    frame = frame.assign(O5=10000.0, O5_supply=10000.0 - difference)
    row = heat_only.measurement_row(frame, "O5_supply", reference)
    assert row["pooled_slope_mw_per_c"] == pytest.approx(40.0, abs=4.0)
    assert row["between_summer_sd_reml"] == pytest.approx(15 * np.sqrt(8 / 7), rel=0.15)
    assert row["between_summer_sd_of_separate_fits"] == pytest.approx(15 * np.sqrt(8 / 7), rel=0.15)
    assert row["summers"] == 8 and row["jackknife_se"] > 0


def test_u1_and_the_measurement_flag():
    frame = pd.DataFrame({"fcst_err_evening": [-300.0, -100.0, 200.0, 400.0, np.nan], "H1": [20.0, 36.0, 36.0, 20.0, 36.0]})
    table = heat_only.forecast_error_table(frame, {"median": 25.0, "p95": 35.0})
    assert table["value_mw"].tolist() == pytest.approx([250.0, 370.0, 50.0, 150.0])
    assert table["days"].tolist() == [4, 4, 4, 2]
    contrasts = pd.DataFrame({"outcome": list(heat_only.CONTRAST_OUTCOMES), "heat_contrast_mw": [8000.0, 8100.0, 8300.0, 1.0, 2.0, 3.0]})
    assert heat_only.measurement_flag(contrasts, table)["flag"] == heat_only.FLAG
    contrasts.loc[2, "heat_contrast_mw"] = 8200.0
    assert heat_only.measurement_flag(contrasts, table)["flag"] == "not flagged"


def test_no_part_c_output_carries_a_summer(tmp_path, monkeypatch, capsys):
    frame, reference = season_sample()
    heat = heat_record()
    values = with_outcomes(frame, linear_outcome(frame, reference) + noise(len(frame), 200.0, 11))
    values["O5_windEIA"] += noise(len(frame), 50.0, 12)
    values["O5_supply"] += noise(len(frame), 50.0, 13)
    values[heat_only.ERROR_COLUMN] = noise(len(frame), 500.0, 14)
    dates = pd.DatetimeIndex(values.index, name="date")
    stored = {
        "INDICES_DAILY_PATH": heat.rename_axis("date").reset_index(),
        "CONTROLS_DAILY_PATH": values[list(heat_only.CONTROL_COLUMNS)].set_axis(dates).reset_index(),
        "OUTCOMES_DAILY_PATH": values[list(heat_only.LOADED_OUTCOMES)].set_axis(dates).reset_index(),
    }
    for name, table in stored.items():
        table.to_csv(tmp_path / f"{name}.csv", index=False, date_format="%Y-%m-%d")
        monkeypatch.setattr(config, name, tmp_path / f"{name}.csv")
    season_values = heat[config.season_mask(heat.index)]
    (tmp_path / "params.json").write_text(json.dumps({"thresholds": {"H1_p95": float(np.quantile(season_values, 0.95))}}))
    monkeypatch.setattr(config, "INDICES_PARAMS_PATH", tmp_path / "params.json")
    monkeypatch.setattr(config, "ensure_dirs", lambda: None)
    out = tmp_path / "out"
    names = ("HEAT_ERROR_PATH", "HEAT_SHAPE_PATH", "HEAT_CONTRAST_PATH", "HEAT_DRIFT_PATH", "HEAT_NOISE_PATH", "HEAT_AUTOCORR_PATH", "HEAT_MEASUREMENT_PATH", "HEAT_LOG")
    for name in names:
        monkeypatch.setattr(config, name, out / getattr(config, name).name)
    run_heat_only.main()
    printed = capsys.readouterr().out
    year = re.compile(r"(?<![\d.])20(1[89]|2[0-5])(?![\d.])")
    assert not year.search(printed)
    sizes = {"s1h_u1_forecast_error.csv": 4, "s1h_u2_shape.csv": 5, "s1h_u3_contrast.csv": 6, "s1h_u4_drift.csv": 3, "s1h_u5_noise.csv": 5, "s1h_u5_autocorrelation.csv": 14, "s1h_u6_measurement.csv": 2}
    for name, rows in sizes.items():
        table = pd.read_csv(out / name)
        assert len(table) == rows, name
        assert not [c for c in table.columns if c.lower() in ("year", "date", "summer")], name
        assert not year.search((out / name).read_text()), name
    log = json.loads((out / "s1h_heat_only.json").read_text())
    assert sorted(log) == ["heat_reference_c", "input_sha256", "measurement", "table_sha256"]
    first = {name: (out / name).read_bytes() for name in [*sizes, "s1h_heat_only.json"]}
    run_heat_only.main()
    assert first == {name: (out / name).read_bytes() for name in first}


def test_no_comments_or_docstrings():
    for path in SOURCES + [config.REPO_ROOT / "tests" / "daily" / "test_heat_only.py"]:
        text = path.read_text(encoding="utf-8")
        tokens = tokenize.generate_tokens(io.StringIO(text).readline)
        assert not [t for t in tokens if t.type == tokenize.COMMENT], path
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                assert ast.get_docstring(node) is None, path
