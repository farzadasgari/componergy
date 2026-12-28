import ast
import datetime
import hashlib
import io
import json
import socket
import subprocess
import tokenize

import numpy as np
import pandas as pd
import pytest

from componergy.daily import config
from componergy.daily.data import caiso_fuel, eia930, outcomes
from componergy.daily.models import main_results
from scripts.daily import run_summer_2026

AGENT = "componergy-test (mailto:tester@example.test)"
SOURCES = [
    config.REPO_ROOT / "scripts" / "daily" / "run_summer_2026.py",
    config.REPO_ROOT / "tests" / "daily" / "test_summer_2026.py",
]
INSIDE = datetime.date(2026, 7, 15)
CSV = b"Time,Solar\n00:00,1\n"
SPAN = config.R1_HOT_C - config.R1_CENTRE_C


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("network use in a test")

    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    predictions = tmp_path / "predictions.md"
    predictions.write_bytes(config.V26_PREDICTIONS_PATH.read_bytes())
    paths = {
        "REPO_ROOT": tmp_path,
        "CAISO_RAW_DIR": tmp_path / "caiso",
        "EIA930_RAW_DIR": tmp_path / "eia",
        "DOWNLOAD_MANIFEST_PATH": tmp_path / "manifest.json",
        "CAISO_ROBOTS_LOG": tmp_path / "old_robots.json",
        "V26_ROBOTS_LOG": tmp_path / "robots.json",
        "V26_DOWNLOAD_LOG": tmp_path / "download.json",
        "V26_GATE_LOG": tmp_path / "gate.json",
        "V26_PREDICTIONS_PATH": predictions,
    }
    for name, path in paths.items():
        monkeypatch.setattr(config, name, path)
    monkeypatch.setattr(config, "ensure_dirs", lambda: None)
    return tmp_path


class FakeResponse:
    def __init__(self, status_code=200, body=b"", headers=None):
        self.status_code = status_code
        self.body = body
        self.headers = {"Content-Type": "text/csv", **(headers or {})}

    def iter_content(self, chunk_size=1):
        yield self.body

    def close(self):
        pass


class FakeSession:
    def __init__(self, robots=b"User-agent: *\nDisallow: /private/\n", gone=()):
        self.robots = robots
        self.gone = gone
        self.urls = []

    def get(self, url, headers=None, stream=None, timeout=None, allow_redirects=None):
        self.urls.append(url)
        if url.endswith("/robots.txt"):
            return FakeResponse(200, self.robots, {"Content-Type": "text/plain"})
        return FakeResponse(404) if any(part in url for part in self.gone) else FakeResponse(200, CSV)


def fetch_two_days(session):
    days = [datetime.date(2026, 6, 1), datetime.date(2026, 6, 2)]
    return run_summer_2026.download(days, environ={eia930.USER_AGENT_ENV: AGENT}, session=session, sleep=lambda s: None, progress=lambda line: None)


def test_the_guard_opens_only_for_the_summer_and_closes_again():
    for day in (INSIDE, datetime.date(2026, 5, 31), datetime.date(2026, 10, 1)):
        with pytest.raises(caiso_fuel.Stop):
            caiso_fuel.check_date(day)
    with eia930.release_summer_2026():
        for day in (datetime.date(2026, 6, 1), INSIDE, datetime.date(2026, 9, 30)):
            assert caiso_fuel.check_date(day) == day
        for day in (datetime.date(2026, 1, 1), datetime.date(2026, 5, 31), datetime.date(2026, 10, 1), datetime.date(2027, 7, 1)):
            with pytest.raises(caiso_fuel.Stop):
                caiso_fuel.check_date(day)
    with pytest.raises(caiso_fuel.Stop):
        caiso_fuel.check_date(INSIDE)


def test_the_guard_closes_after_an_error():
    with pytest.raises(RuntimeError):
        with eia930.release_summer_2026():
            raise RuntimeError
    assert not eia930.is_released(INSIDE)


def test_only_two_more_eia_files_are_released():
    name = "EIA930_BALANCE_2026_Jul_Dec.csv"
    with pytest.raises(eia930.HoldoutViolation):
        eia930.assert_allowed(name)
    with eia930.release_summer_2026():
        assert eia930.assert_allowed(name) == name
        for other in ("EIA930_BALANCE_2027_Jan_Jun.csv", "EIA930_INTERCHANGE_2026_Jul_Dec.csv", None):
            with pytest.raises(eia930.HoldoutViolation):
                eia930.assert_allowed(other)
    assert len(eia930.ALLOWLIST) == 21


def test_outcome_lock_follows_the_release():
    def hours(first, last):
        return pd.Series(1.0, index=pd.date_range(first, last, freq="h"))

    summer = hours("2026-06-01 08:00", "2026-10-01 07:00")
    with pytest.raises(ValueError):
        outcomes.assert_locked(summer)
    with eia930.release_summer_2026():
        outcomes.assert_locked(summer)
        for series in (hours("2026-05-31 08:00", "2026-06-02 00:00"), hours("2026-09-30 08:00", "2026-10-01 08:00")):
            with pytest.raises(ValueError):
                outcomes.assert_locked(series)


def test_download_checks_robots_first_and_keeps_no_contact(isolated):
    session = FakeSession(gone=("20260602/demand",))
    result = fetch_two_days(session)
    assert session.urls[:2] == ["https://www.caiso.com/robots.txt", "https://www.eia.gov/robots.txt"]
    assert len(session.urls) == 2 + 4 + 2 and result["present"] == {"fuelsource": 2, "demand": 1}
    log = json.loads((isolated / "download.json").read_text())
    assert [r["url"] for r in log["requests"]] == session.urls
    assert log["missing"]["demand"]["2026-06-02"]["status"] == 404
    assert (isolated / "eia" / "EIA930_BALANCE_2026_Jul_Dec.csv").read_bytes() == CSV
    for name in ("download.json", "robots.json", "manifest.json"):
        assert "tester@example.test" not in (isolated / name).read_text()
    again = FakeSession()
    assert fetch_two_days(again)["present"]["demand"] == 2
    assert len(again.urls) == 3


def test_a_disallowed_url_stops_before_any_data_request(isolated):
    session = FakeSession(robots=b"User-agent: *\nDisallow: /electricity/\n")
    with pytest.raises(caiso_fuel.Stop, match="disallows 2 of 6"):
        fetch_two_days(session)
    assert all(url.endswith("/robots.txt") for url in session.urls)


def test_changed_predictions_stop_the_download(isolated):
    config.V26_PREDICTIONS_PATH.write_text("changed")
    session = FakeSession()
    with pytest.raises(caiso_fuel.Stop, match="predictions"):
        fetch_two_days(session)
    assert session.urls == []


def test_the_predictions_match_the_recorded_hash():
    assert hashlib.sha256(config.V26_PREDICTIONS_PATH.read_bytes()).hexdigest() == config.V26_PREDICTIONS_SHA256


@pytest.mark.skipif(not (config.REPO_ROOT / ".git").exists(), reason="this copy has no git history")
def test_the_committed_predictions_match_the_recorded_hash():
    done = subprocess.run(["git", "show", "HEAD:docs/daily/predictions_2026.md"], cwd=config.REPO_ROOT, capture_output=True, check=True)
    assert hashlib.sha256(done.stdout).hexdigest() == config.V26_PREDICTIONS_SHA256


def test_eia_rows_outside_the_summer_are_dropped():
    dates = ["5/31/2026", "6/1/2026", "9/30/2026", "10/1/2026", "7/1/2026"]
    chunk = pd.DataFrame({"Balancing Authority": ["CISO"] * 4 + ["PACW"], "Data Date": dates})
    roles = {"ba_code": "Balancing Authority", "data_date": "Data Date", "local_time": None}
    rows = run_summer_2026.summer_rows(chunk, roles, config.V26_FIRST, config.V26_LAST)
    assert rows["Data Date"].tolist() == ["6/1/2026", "9/30/2026"]


def gate_table(valid=122, closure=300.0):
    days = pd.date_range(config.V26_FIRST, config.V26_LAST, freq="D")
    table = pd.DataFrame(1.0, index=days, columns=list(main_results.OUTCOMES))
    table["O5"] = table["O5_supply"] = 3.0
    table["closure_evening"] = closure
    table.iloc[valid:, :] = np.nan
    return table, [d.date() for d in days]


@pytest.mark.parametrize("valid, closure, shift, passed", [(116, 700.0, 0, True), (115, 300.0, 0, False), (122, 700.1, 0, False), (122, 300.0, 1, False)])
def test_gate_limits(valid, closure, shift, passed):
    table, days = gate_table(valid, closure)
    numbers, checks = run_summer_2026.gate_numbers(table, {2026: {"best_shift": shift, "r": {0: 1.0}}}, days)
    assert numbers["valid_evenings"] == valid and all(checks.values()) is passed


@pytest.mark.parametrize("log", [{}, {"passed": False}])
def test_no_result_without_a_passed_gate(isolated, log, monkeypatch):
    eia930.write_json(log, config.V26_GATE_LOG)
    monkeypatch.setattr(run_summer_2026, "combined_frame", lambda: pytest.fail("2026 outcomes were read"))
    with pytest.raises(caiso_fuel.Stop, match="gate"):
        run_summer_2026.run_results()


def nine_summers(battery_late=-100.0, battery_slope=20.0):
    days = main_results.season_days(config.V26_YEARS)
    rng = np.random.default_rng(4)
    heat = 29.5 + 2.7 * rng.standard_normal(len(days))
    hc = heat - config.R1_CENTRE_C
    frame = pd.DataFrame(
        {
            "H1": heat,
            "H2": heat - 14 + rng.standard_normal(len(days)),
            "D1": np.repeat(rng.normal(0, 0.8, 9), 122) + 0.3 * rng.standard_normal(len(days)),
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
    for name in main_results.OUTCOMES:
        frame[name] = 9000 + 100 * hc + rng.normal(0, 50, len(days))
    frame["O2"] = 9000 + 900 * hc + rng.normal(0, 50, len(days))
    frame["O4"] = 3000 + 80 * hc + rng.normal(0, 50, len(days))
    frame["O6"] = 4000 + battery_slope * hc + rng.normal(0, 50, len(days))
    frame["O5"] = frame["O2"] + frame["O4"] + frame["O6"]
    parts = []
    for hour in range(24):
        slope = battery_late if hour in config.V26_LATE_HOURS else 60.0
        parts.append(pd.DataFrame({"date": days, "hour": hour, "gas": 500 * hc + rng.normal(0, 50, len(days)), "imports": 30 * hc, "batteries": slope * hc + rng.normal(0, 50, len(days))}))
    return frame, pd.concat(parts, ignore_index=True)


@pytest.fixture(scope="module")
def levels():
    return {"H1": (config.R1_CENTRE_C, config.R1_HOT_C), "H2": (15.0, 19.0), "H1_mean3": (29.0, 33.0), "D1": (0.0, 1.2)}


def test_predictions_recover_planted_values(levels):
    frame, hours = nine_summers()
    interaction = main_results.interaction_tables(frame, levels)[0]
    table = run_summer_2026.predictions(frame, hours, levels, interaction, draws=60)[0].set_index("prediction")
    assert table.loc["P-a", "value"] == pytest.approx(0.9, abs=0.02)
    assert table.loc["P-b", "value"] == pytest.approx(20 * SPAN, abs=40)
    assert table.loc["P-d", "value"] == pytest.approx(-100 * SPAN, abs=40)
    assert set(table["met"]) == {"met"}
    assert (table["low"] <= table["value"]).all() and (table["value"] <= table["high"]).all()


def test_predictions_can_fail(levels):
    frame, hours = nine_summers(battery_late=100.0, battery_slope=400.0)
    interaction = pd.DataFrame([{"outcome": "O5", "era": "linear", "x_obs_mw": 900.0, "low": 100.0, "high": 1700.0, "class": "super-additive"}])
    table = run_summer_2026.predictions(frame, hours, levels, interaction, draws=20)[0].set_index("prediction")
    assert table["met"].to_dict() == {"P-a": "not met", "P-b": "not met", "P-c": "not met", "P-d": "not met"}


def test_all_tables_and_figures_with_nine_summers(levels, tmp_path, monkeypatch):
    frame, hours = nine_summers()
    monkeypatch.setattr(run_summer_2026, "beside", lambda new, name, keys: new)
    tables = run_summer_2026.analyse(frame, hours, levels, draws=20)[0]
    assert set(tables["w1_t1_mean"]["t_df"]) == {8} and set(tables["w1_t2_change"]["t_df"]) == {6}
    assert set(tables["w1_t4_interaction"]["t_df"]) == {6} and set(tables["w1_t5_dryness"]["t_df"]) == {8}
    change = tables["w1_t2_change"].iloc[0]
    assert change["change_over_7_years"] == pytest.approx(change["change"] * 7 / 8)
    assert len(tables["w3_hours"]) == 3 * 3 * 12 and set(tables["w3_hours"]["year"]) == {2024, 2025, 2026}
    assert "share of mean evening discharge, 2021 to 2026" in set(tables["w4_robustness"]["variant"])
    for name, figure in (("a", run_summer_2026.draw_summers(tables["f1_data"])), ("b", run_summer_2026.draw_hours(tables["w3_hours"]))):
        paths = {kind: tmp_path / f"{name}.{kind}" for kind in ("pdf", "png")}
        run_summer_2026.save_figure(figure, paths)
        assert paths["pdf"].read_bytes().startswith(b"%PDF") and paths["png"].read_bytes().startswith(b"\x89PNG")


def test_earlier_values_stand_beside_the_new_ones(tmp_path, monkeypatch):
    path = tmp_path / "t1.csv"
    path.write_text("outcome,year,contrast_mw\nO5,2025,10\n")
    monkeypatch.setattr(config, "R1_TABLE_PATHS", {"t1_summers": path})
    new = pd.DataFrame({"outcome": ["O5", "O5"], "year": [2025, 2026], "contrast_mw": [11.0, 12.0]})
    out = run_summer_2026.beside(new, "t1_summers", ["outcome", "year"])
    assert out["contrast_mw_2018_2025"].iloc[0] == 10 and np.isnan(out["contrast_mw_2018_2025"].iloc[1])


def test_no_comments_or_docstrings():
    for path in SOURCES:
        text = path.read_text(encoding="utf-8")
        tokens = tokenize.generate_tokens(io.StringIO(text).readline)
        assert not [t for t in tokens if t.type == tokenize.COMMENT], path
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                assert ast.get_docstring(node) is None, path
