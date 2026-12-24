import ast
import io
import socket
import tokenize

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from componergy.daily import config
from componergy.daily.models import inference, main_results
from scripts.daily import run_main_results

SOURCES = [
    config.REPO_ROOT / "src" / "componergy" / "daily" / "models" / "main_results.py",
    config.REPO_ROOT / "scripts" / "daily" / "run_main_results.py",
    config.REPO_ROOT / "tests" / "daily" / "test_main_results.py",
]
SPAN = config.R1_HOT_C - config.R1_CENTRE_C


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("network use in a test")

    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)


@pytest.fixture(scope="module")
def frame():
    days = main_results.season_days()
    rng = np.random.default_rng(5)
    heat = 29.5 + 2.7 * rng.standard_normal(len(days)) + 1.5 * np.sin((days.dayofyear.to_numpy() - 150) / 40)
    dryness = np.repeat(rng.normal(0, 0.8, 8), 122) + 0.3 * rng.standard_normal(len(days))
    return pd.DataFrame(
        {
            "H1": heat,
            "H2": heat - 14 + rng.standard_normal(len(days)),
            "D1": dryness,
            "lag1": np.roll(heat, 1),
            "lag2": np.roll(heat, 2),
            "H1_mean3": (heat + np.roll(heat, 1) + np.roll(heat, 2)) / 3,
            "day_of_week": days.dayofweek,
            "ca_holiday": ((days.month == 7) & (days.day == 4)).astype(int),
            "day_of_year": days.dayofyear,
            "year_centred": days.year - 2020,
            "henry_hub_usd_mmbtu": rng.uniform(2, 8, len(days)),
        },
        index=days,
    )


@pytest.fixture(scope="module")
def levels():
    return {"H1": (config.R1_CENTRE_C, config.R1_HOT_C), "H2": (15.0, 19.0), "H1_mean3": (29.0, 33.0), "D1": (0.0, 1.2)}


def with_outcomes(frame, seed=9):
    rng = np.random.default_rng(seed)
    hc = frame["H1"] - config.R1_CENTRE_C
    out = frame.copy()
    for name in main_results.OUTCOMES:
        out[name] = 9000 + (400 + 30 * frame["year_centred"]) * hc + 500 * frame["D1"] + rng.normal(0, 300, len(frame))
    out["O5"] = out["O2"] + out["O4"] + out["O6"]
    return out


def hour_rows(frame, value):
    rows = [pd.DataFrame({"date": frame.index, "hour": h, **{s: value(s, h) for s in main_results.SOURCES}}) for h in range(24)]
    return pd.concat(rows, ignore_index=True)


def test_spline_matches_the_existing_basis_and_is_linear_outside():
    values = np.random.default_rng(0).normal(30, 3, 200)
    knots = main_results.quantile_knots(values, 4)
    assert np.allclose(main_results.natural_spline(values, knots), inference.natural_basis(values, inference.spline_knots(values, 4)))
    outside = main_results.natural_spline([50.0, 51.0, 52.0], knots)
    assert np.allclose(outside[2] - 2 * outside[1] + outside[0], 0, atol=1e-9)


def test_known_answer_without_noise(frame, levels):
    table = main_results.known_answer(frame, levels, replicates=400).set_index("case")
    exact = table.loc["no noise"]
    assert exact["largest_slope_error"] < 1e-5
    assert exact["g_recovered"] == pytest.approx(main_results.KNOWN_INTERACTION, abs=1e-5)
    assert exact["drift_recovered"] == pytest.approx(main_results.KNOWN_DRIFT, abs=1e-5)
    noisy = table.loc["noise, interaction with the summer mean"]
    assert noisy["g_recovered"] == pytest.approx(main_results.KNOWN_INTERACTION, abs=8)
    assert 0.90 < noisy["g_coverage"] < 0.99


def test_heat_contrasts_recover_planted_values(frame, levels):
    hc = frame["H1"] - config.R1_CENTRE_C
    data = frame.assign(O2=5000 + (300 + 20 * frame["year_centred"]) * hc + 70 * frame["D1"])
    result = main_results.fit(data, "O2", levels)
    assert np.allclose(result["contrasts"], SPAN * (300 + 20 * (result["years"] - 2020)), atol=1e-5)
    change = main_results.change_interval(result, main_results.summer_table(data), 7 * SPAN)
    assert change["change"] == pytest.approx(7 * 20 * SPAN, abs=1e-5)
    assert change["t_df"] == 5


def test_both_stages_agree_with_the_existing_i4_code(frame, levels):
    data = with_outcomes(frame)
    result = main_results.fit(data, "O5", levels, c2=True)
    heat = data["H1"].to_numpy()
    curve = main_results.spline(heat, 4)[:, 1:]
    fixed = np.column_stack([curve, main_results.calendar_columns(data, "common")])
    optional = {**main_results.shared_columns(data), **main_results.heat_controls(data)}
    slopes, _, absorbed = inference.first_stage(data.index.year.to_numpy(), heat - config.R1_CENTRE_C, fixed, optional)
    y = data["O5"].to_numpy()
    assert absorbed == result["stage"]["absorbed"] == ["year"]
    assert np.allclose(slopes @ y, result["slopes"], rtol=1e-7)
    summers = main_results.summer_table(data)
    z = np.column_stack([np.ones(8), summers["dryness"], summers["year"]])
    other = inference.second_stage(slopes, z, y[:, None], np.zeros(len(y)), [0.0])[0.0]
    row = main_results.interaction_row(result, summers, 1.0, "linear")
    assert row["x_obs_mw"] == pytest.approx(other["estimate"][0], rel=1e-6)
    assert (row["low"], row["high"]) == pytest.approx((other["lo"][0], other["hi"][0]), rel=1e-6)


@pytest.mark.parametrize("era", ["linear", "step"])
def test_second_stage_matches_statsmodels(frame, era):
    summers = main_results.summer_table(frame)
    years = summers.index.to_numpy()
    slopes = np.random.default_rng(1).normal(500, 60, 8)
    time = summers["year"] if era == "linear" else pd.Series((years >= 2021).astype(float), index=years)
    fitted = sm.OLS(slopes, np.column_stack([np.ones(8), summers["dryness"], time])).fit()
    beta, error, df = main_results.second_stage(slopes, years, summers, era)
    assert df == 5 and np.allclose(beta, fitted.params) and np.allclose(error, fitted.bse)


@pytest.mark.parametrize(
    "low, high, expected",
    [
        (10, 900, "super-additive"),
        (-900, -10, "sub-additive"),
        (-300, 400, "additive"),
        (-300, 700, "inconclusive"),
        (50, 400, "smaller than SESOI"),
        (-620, 620, "additive"),
    ],
)
def test_classes(low, high, expected):
    assert main_results.classify(low, high) == expected


def test_interaction_tables_leave_out_each_summer(frame, levels):
    data = with_outcomes(frame)
    table, dropped, factor = main_results.interaction_tables(data, levels)
    hot, typical = data["H1"] >= config.R1_HOT_C, data["H1"].between(*config.R1_TYPICAL_C)
    assert factor == pytest.approx(1.2 * (data["H1"][hot].mean() - data["H1"][typical].mean()))
    assert len(table) == 12 and len(dropped) == 48
    assert set(table["t_df"]) == {5} and set(dropped["t_df"]) == {4}


@pytest.mark.parametrize("interaction", [False, True])
@pytest.mark.parametrize("c2", [False, True])
def test_dryness_effect_recovers_planted_values(frame, interaction, c2):
    hc = frame["H1"] - config.R1_CENTRE_C
    bend = 60.0 if interaction else 0.0
    data = frame.assign(O5=7000 + 200 * hc + 450 * frame["D1"] + bend * hc * frame["D1"])
    value = main_results.dryness_effect(data, "O5", 1.2, interaction, c2)
    assert value == pytest.approx(1.2 * (450 + bend * hc.mean()), abs=1e-5)


def test_week_blocks_cover_every_day_once(frame):
    rows = frame[frame.index.year.isin(config.R1_HOUR_YEARS)]
    blocks = main_results.block_rows(rows.index)
    assert [len(b) for b in blocks] == [18, 18]
    assert sorted(np.concatenate([i for b in blocks for i in b])) == list(range(len(rows)))
    assert all(len(b[0]) == 7 and len(b[-1]) == 3 for b in blocks)
    assert rows.index[blocks[1][0]][0] == pd.Timestamp("2025-06-01")


def test_hour_table_recovers_planted_contrasts_and_repeats(frame, levels):
    hc = (frame["H1"] - config.R1_CENTRE_C).to_numpy()
    noise = np.random.default_rng(3).normal(0, 100, len(frame))
    size = {"gas": 300.0, "imports": 100.0, "batteries": -50.0}
    hours = hour_rows(frame, lambda s, h: 1000 + size[s] * hc * (h / 12) + noise)
    first = main_results.hour_table(frame, hours, levels, draws=60)
    second = main_results.hour_table(frame, hours, levels, draws=60)
    pd.testing.assert_frame_equal(first, second)
    assert len(first) == 36 and (first["low"] < first["high"]).all()
    row = first[(first["source"] == "gas") & (first["hour"] == 18)].iloc[0]
    assert row["contrast_mw"] == pytest.approx(300 * 1.5 * SPAN, abs=150)


def test_hour_mean_needs_every_hour(frame):
    hours = hour_rows(frame, lambda s, h: float(h))
    first = hours["date"] == frame.index[0]
    values = main_results.hour_mean(hours[~(first & (hours["hour"] == 19))], "gas", (18, 19, 20))
    assert np.isnan(values.iloc[0]) and (values.iloc[1:] == 19).all()


def test_hour_stamps_are_hour_ends():
    stamps = pd.Series(["2024-07-01 00:00", "2024-07-01 01:00", "2024-07-01 08:00"])
    start = main_results.local_start(stamps)
    assert start.tolist() == [pd.Timestamp("2024-06-30 16:00"), pd.Timestamp("2024-06-30 17:00"), pd.Timestamp("2024-07-01 00:00")]


def test_hourly_tables_must_rebuild_the_daily_outcomes(frame):
    hours = hour_rows(frame, lambda s, h: float(h))
    data = frame.assign(O2=19.0, O4=19.0, O6=19.0, O5=57.0)
    assert max(main_results.checks(data, hours).values()) == 0
    with pytest.raises(ValueError, match="rebuild"):
        main_results.checks(data, hours.assign(hour=(hours["hour"] + 1) % 24))


def test_robustness_variants(frame, levels):
    data = with_outcomes(frame)
    hours = hour_rows(frame, lambda s, h: data["O2"].to_numpy() + h)
    table, detail = main_results.robustness_tables(data, hours, levels)
    base = table[(table["variant"] == "base") & (table["outcome"] == "O6")].iloc[0]
    direct = main_results.mean_interval(main_results.fit(data, "O6", levels)["contrasts"])
    assert base["mean_contrast"] == pytest.approx(direct["mean"])
    share = table[table["unit"] == "share"].iloc[0]
    assert share["summers"] == 5 and abs(share["mean_contrast"]) < 1
    assert len(detail) == 5 * 2 * 8 + 2 * 5


def test_levels_on_typical_days(frame):
    data = with_outcomes(frame)
    table = main_results.level_table(data)
    row = table[(table["outcome"] == "O4") & (table["days"] == "typical") & (table["year"] == 2022)].iloc[0]
    part = data[(data.index.year == 2022) & (data["H1"] >= 27.107) & (data["H1"] <= 31.037)]
    assert row["count"] == len(part) and row["mean_mw"] == pytest.approx(part["O4"].mean())


def test_rows_after_the_lock_date_are_refused(tmp_path, monkeypatch, frame):
    path = tmp_path / "outcomes_daily.csv"
    pd.DataFrame({"date": ["2025-09-30", "2026-06-01"], **{n: [1.0, 2.0] for n in main_results.OUTCOMES}}).to_csv(path, index=False)
    monkeypatch.setattr(config, "OUTCOMES_DAILY_PATH", path)
    with pytest.raises(ValueError, match="lock date"):
        main_results.load_frame(frame)


def test_figure_is_written_as_pdf_and_png(frame, levels, tmp_path, monkeypatch):
    table = main_results.figure_table(with_outcomes(frame), levels, draws=20)
    assert len(table) == 24 and (table["low"] < table["high"]).all()
    paths = {kind: tmp_path / f"f1.{kind}" for kind in ("pdf", "png")}
    monkeypatch.setattr(config, "R1_FIGURE_PATHS", paths)
    run_main_results.save_figure(run_main_results.draw_figure(table))
    assert paths["pdf"].read_bytes().startswith(b"%PDF") and paths["png"].read_bytes().startswith(b"\x89PNG")


def test_no_comments_or_docstrings():
    for path in SOURCES:
        text = path.read_text(encoding="utf-8")
        tokens = tokenize.generate_tokens(io.StringIO(text).readline)
        assert not [t for t in tokens if t.type == tokenize.COMMENT], path
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                assert ast.get_docstring(node) is None, path
