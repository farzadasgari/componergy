import ast
import datetime
import inspect
import io
import socket
import tokenize

import numpy as np
import pandas as pd
import pytest

from componergy.daily import config
from componergy.daily.data import caiso_fuel, eia930

AGENT = "componergy-test (mailto:tester@example.test)"
ALLOW_SOME = b"User-agent: *\nDisallow: /private/\n"
PAGE = "https://www.caiso.com/page"


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("network access in a test")

    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(config, "CAISO_RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(config, "CAISO_BULK_LOG", tmp_path / "logs" / "download.json")
    monkeypatch.setattr(config, "DOWNLOAD_MANIFEST_PATH", tmp_path / "manifest.json")
    monkeypatch.setattr(config, "CAISO_ROBOTS_LOG", tmp_path / "logs" / "robots.json")
    monkeypatch.setattr(config, "CAISO_PROBE_LOG", tmp_path / "logs" / "probe.json")


class FakeResponse:
    def __init__(self, status_code=200, body=b"", headers=None):
        self.status_code = status_code
        self.body = body
        self.headers = dict(headers or {})

    def iter_content(self, chunk_size=1):
        yield self.body

    def close(self):
        pass


class FakeSession:
    def __init__(self, robots=None, pages=None):
        self.robots = robots or FakeResponse(200, ALLOW_SOME, {"Content-Type": "text/plain"})
        self.pages = pages or {}
        self.urls = []
        self.agents = []

    def get(self, url, headers=None, stream=None, timeout=None, allow_redirects=None):
        assert allow_redirects is False
        self.urls.append(url)
        self.agents.append(headers["User-Agent"])
        if url.endswith("/robots.txt"):
            return self.robots
        return self.pages.get(url, FakeResponse(200, b"ok"))


def gate(session):
    return caiso_fuel.Gate(AGENT, session=session, sleep=lambda s: None)


def test_robots_is_read_once_and_every_request_is_logged():
    session = FakeSession()
    first = gate(session)
    assert first.get(PAGE)["body"] == b"ok"
    first.get(PAGE)
    assert session.urls == ["https://www.caiso.com/robots.txt", PAGE, PAGE]
    assert set(session.agents) == {AGENT}
    log = eia930.read_json(config.CAISO_PROBE_LOG)
    assert [r["url"] for r in log["requests"]] == session.urls
    assert [d["url"] for d in first.hosts["www.caiso.com"]["decisions"]] == [PAGE]
    again = FakeSession()
    gate(again).get(PAGE)
    assert again.urls == [PAGE]


def test_disallowed_path_is_never_requested():
    session = FakeSession()
    with pytest.raises(caiso_fuel.Stop, match="disallows"):
        gate(session).get("https://www.caiso.com/private/x")
    assert session.urls == ["https://www.caiso.com/robots.txt"]


@pytest.mark.parametrize(
    "response",
    [
        FakeResponse(500),
        FakeResponse(403),
        FakeResponse(200, b"<html></html>", {"Content-Type": "text/html"}),
        FakeResponse(301, headers={"Location": "https://other.example.test/robots.txt"}),
    ],
)
def test_unreadable_robots_stops(response):
    session = FakeSession(robots=response)
    with pytest.raises(caiso_fuel.Stop):
        gate(session).get(PAGE)
    assert PAGE not in session.urls


def test_missing_robots_allows():
    session = FakeSession(robots=FakeResponse(404))
    assert gate(session).get(PAGE)["status"] == 200


def test_cross_host_redirect_stops():
    session = FakeSession(pages={PAGE: FakeResponse(302, headers={"Location": "https://other.example.test/p"})})
    with pytest.raises(caiso_fuel.Stop, match="cross-host"):
        gate(session).get(PAGE)
    assert not any("other.example.test" in url for url in session.urls)


def test_same_host_redirect_is_checked_against_robots():
    session = FakeSession(pages={PAGE: FakeResponse(302, headers={"Location": "/private/p"})})
    with pytest.raises(caiso_fuel.Stop, match="disallows"):
        gate(session).get(PAGE)
    assert not any("private" in url for url in session.urls)


def test_plain_http_stops():
    with pytest.raises(caiso_fuel.Stop):
        gate(FakeSession()).get("http://www.caiso.com/page")


def test_date_guard():
    assert caiso_fuel.check_date(datetime.date(2025, 12, 31)) == datetime.date(2025, 12, 31)
    assert caiso_fuel.check_date(caiso_fuel.PROBE_DATE) == datetime.date(2020, 7, 15)
    with pytest.raises(caiso_fuel.Stop):
        caiso_fuel.check_date(datetime.date(2026, 1, 1))


def test_user_agent_comes_only_from_the_environment():
    assert caiso_fuel.user_agent_from_env({caiso_fuel.USER_AGENT_ENV: AGENT}) == AGENT
    for environ in ({}, {caiso_fuel.USER_AGENT_ENV: "componergy (contact: YOUR_EMAIL)"}):
        with pytest.raises(caiso_fuel.Stop):
            caiso_fuel.user_agent_from_env(environ)
    source = inspect.getsource(caiso_fuel)
    assert "@" not in source.replace("@staticmethod", "")


CSV = b"Time,Solar,Batteries\n00:00,1,2\n00:05,3,4\n00:10,5,6\n"
ENVIRON = {caiso_fuel.USER_AGENT_ENV: AGENT}


def probe_session(response):
    return FakeSession(pages={caiso_fuel.history_url(caiso_fuel.PROBE_DATE): response})


def test_history_url_refuses_2026():
    assert "/20200715/" in caiso_fuel.history_url(datetime.date(2020, 7, 15))
    for call in (caiso_fuel.history_url, caiso_fuel.raw_path):
        with pytest.raises(caiso_fuel.Stop):
            call(datetime.date(2026, 7, 15))


def test_probe_describes_the_file_and_a_second_run_makes_no_request():
    session = probe_session(FakeResponse(200, CSV, {"Content-Type": "text/csv"}))
    report, made = caiso_fuel.probe(ENVIRON, session=session, sleep=lambda s: None)
    assert made == 2
    assert report["probe"]["columns"] == ["Time", "Solar", "Batteries"]
    assert report["probe"]["data_rows"] == 3
    assert report["probe"]["label_steps_minutes"] == [5]
    assert AGENT not in config.CAISO_PROBE_LOG.read_text()
    assert AGENT not in config.DOWNLOAD_MANIFEST_PATH.read_text()
    first = config.CAISO_PROBE_LOG.read_bytes()
    again, made = caiso_fuel.probe({}, session=FakeSession(), sleep=lambda s: None)
    assert made == 0
    assert again == report
    assert config.CAISO_PROBE_LOG.read_bytes() == first


def test_html_instead_of_csv_stops():
    session = probe_session(FakeResponse(200, b"<html></html>", {"Content-Type": "text/html"}))
    with pytest.raises(caiso_fuel.Stop, match="HTML"):
        caiso_fuel.probe(ENVIRON, session=session, sleep=lambda s: None)
    assert not caiso_fuel.raw_path(caiso_fuel.PROBE_DATE).exists()


def run_download(days, session, environ=ENVIRON):
    return caiso_fuel.download(days, environ=environ, session=session, sleep=lambda s: None)


def test_date_list():
    days = caiso_fuel.date_list()
    assert len(days) == len(set(days)) == 1312 + 244
    assert days[0] == datetime.date(2018, 6, 1)
    assert days[-1] == datetime.date(2025, 9, 30)


def test_2026_in_the_request_list_stops_before_any_request():
    session = FakeSession()
    with pytest.raises(caiso_fuel.Stop):
        run_download([datetime.date(2020, 7, 15), datetime.date(2026, 6, 1)], session)
    assert session.urls == []


def test_download_records_missing_days_and_does_not_ask_again():
    good, gone = datetime.date(2020, 7, 1), datetime.date(2020, 7, 2)
    session = FakeSession(
        pages={
            caiso_fuel.history_url(good): FakeResponse(200, CSV, {"Content-Type": "text/csv"}),
            caiso_fuel.history_url(gone): FakeResponse(404),
        }
    )
    assert run_download([good, gone], session) == 3
    assert eia930.read_json(config.CAISO_BULK_LOG)["missing"][gone.isoformat()]["status"] == 404
    again = FakeSession()
    assert run_download([good, gone], again, environ={}) == 0
    assert again.urls == []


@pytest.mark.parametrize("status", [403, 500])
def test_refusal_or_repeated_server_error_stops(status):
    day = datetime.date(2020, 7, 1)
    session = FakeSession(pages={caiso_fuel.history_url(day): FakeResponse(status)})
    with pytest.raises(caiso_fuel.Stop):
        run_download([day], session)
    assert len(session.urls) == (2 if status == 403 else 1 + eia930.RETRIES + 1)


def clock_labels(skip=()):
    return [f"{m // 60}:{m % 60:02d}" for m in range(0, 1440, 5) if m // 60 not in skip]


def frame_of(labels, blank_hour=None):
    values = pd.DataFrame({"large_hydro": np.arange(len(labels), dtype=float)})
    if blank_hour is not None:
        values[[label.startswith(f"{blank_hour}:") for label in labels]] = np.nan
    return values


def test_twelve_values_make_one_hour_labelled_at_its_end():
    day = datetime.date(2020, 7, 15)
    labels = clock_labels()
    hourly = caiso_fuel.hourly_day(day, labels, frame_of(labels))
    assert len(hourly) == 24
    assert hourly.index[0] == pd.Timestamp("2020-07-15 08:00")
    assert hourly["large_hydro"].iloc[0] == np.arange(12).mean()
    assert hourly["large_hydro"].iloc[1] == np.arange(12, 24).mean()
    assert set(hourly["n_5min"]) == {12}


def test_trailing_midnight_row_of_the_next_day_is_dropped():
    day = datetime.date(2020, 7, 15)
    labels = clock_labels() + ["0:00"]
    values = frame_of(labels)
    hourly = caiso_fuel.hourly_day(day, labels, values)
    assert set(hourly["n_5min"]) == {12}
    assert hourly["large_hydro"].iloc[0] == np.arange(12).mean()
    with pytest.raises(caiso_fuel.Stop):
        caiso_fuel.hourly_day(day, ["0:00", "0:00", "0:05"], frame_of([0, 1, 2]))


def test_spring_forward_day_has_23_unique_hours():
    day = datetime.date(2020, 3, 8)
    labels = clock_labels()
    hourly = caiso_fuel.hourly_day(day, labels, frame_of(labels, blank_hour=2))
    assert len(hourly) == 23
    assert hourly.index.is_unique
    assert set(hourly["n_5min"]) == {12}
    with pytest.raises(caiso_fuel.Stop):
        caiso_fuel.hourly_day(day, labels, frame_of(labels))


def test_fall_back_day_has_25_hours_and_the_ambiguous_ones_are_empty():
    day = datetime.date(2020, 11, 1)
    labels = clock_labels()
    hourly = caiso_fuel.hourly_day(day, labels, frame_of(labels))
    assert len(hourly) == 25
    assert hourly.index.is_unique
    empty = hourly.index[hourly["n_5min"] == 0]
    assert list(empty) == [pd.Timestamp("2020-11-01 09:00"), pd.Timestamp("2020-11-01 10:00")]
    assert hourly["large_hydro"].isna().sum() == 2


def test_day_file_is_read_with_snake_case_names(tmp_path):
    path = tmp_path / "day.csv"
    path.write_bytes(b"Time,Natural gas,Large hydro\n0:00,1,\n")
    labels, values = caiso_fuel.read_day(path)
    assert labels == ["0:00"]
    assert list(values.columns) == ["natural_gas", "large_hydro"]
    path.write_bytes(b"Time,Natural gas\n0:00,x\n")
    with pytest.raises(caiso_fuel.Stop):
        caiso_fuel.read_day(path)


def test_shift_detection_finds_one_hour():
    index = pd.date_range("2019-07-01", periods=400, freq="h")
    base = pd.Series(np.random.default_rng(42).normal(size=400), index=index)
    late = caiso_fuel.shift_series(base, -1)
    correlations, hours = caiso_fuel.shift_correlations(base, late)
    assert caiso_fuel.best_shift(correlations) == 1
    assert correlations[1] == pytest.approx(1.0)
    assert hours > 390
    assert caiso_fuel.best_shift({-1: 0.5, 0: 0.9, 1: 0.9}) is None


def test_low_or_conflicting_shift_stops():
    names = [*caiso_fuel.SHIFT_WINDOWS, "pooled"]
    good = {"window": names, "best_shift": [0, 0, 0], "r_shift_+0": [0.95, 0.95, 0.95]}
    assert caiso_fuel.chosen_shift(pd.DataFrame(good)) == 0
    for change in ({"best_shift": [0, 1, 0]}, {"r_shift_+0": [0.95, 0.85, 0.95]}):
        with pytest.raises(caiso_fuel.Stop):
            caiso_fuel.chosen_shift(pd.DataFrame({**good, **change}))


def test_fill_uses_only_the_declared_offset():
    table = pd.DataFrame(
        {"halfyear": ["2019H1", "2019H2", "2020H2", "2021H1"], "median_eia_minus_caiso_mw": [900.0, 10.0, 30.0, 900.0]}
    )
    offset = caiso_fuel.adjacent_offset(table, "median_eia_minus_caiso_mw")
    assert offset == 20.0
    part = pd.Series(100.0, index=pd.date_range("2019-10-01 20:00", "2019-10-02 01:00", freq="h"))
    hours = caiso_fuel.gap_hours()
    fill = caiso_fuel.gap_fill(part, offset, "hydro_mw", "rule", hours)
    assert fill["utc_time"].min() == caiso_fuel.GAP_FIRST
    assert set(fill["hydro_mw"]) == {120.0}
    eia = pd.Series([1.0, np.nan, np.nan], index=pd.to_datetime(["2019-10-01 21:00", "2019-10-01 22:00", "2021-01-01 00:00"]))
    out = caiso_fuel.with_fill(eia, fill.set_index("utc_time")["hydro_mw"], hours)
    assert out.iloc[0] == 1.0 and out.iloc[1] == 120.0 and np.isnan(out.iloc[2])


def test_jjas_grid_starts_in_july_2018():
    grid = caiso_fuel.jjas_grid()
    assert grid.is_unique
    assert grid[0] == pd.Timestamp("2018-07-01 08:00")
    assert len(grid) == (92 + 7 * 122) * 24


def test_demand_files_are_a_separate_kind():
    day = datetime.date(2020, 7, 15)
    assert caiso_fuel.history_url(day, "demand").endswith("/outlook/history/20200715/demand.csv")
    assert caiso_fuel.raw_path(day, "demand") != caiso_fuel.raw_path(day)
    session = FakeSession(pages={caiso_fuel.history_url(day, "demand"): FakeResponse(404)})
    assert caiso_fuel.download([day], environ=ENVIRON, session=session, sleep=lambda s: None, kind="demand") == 2
    log = eia930.read_json(config.CAISO_BULK_LOG)
    assert day.isoformat() in log["missing_demand"]
    assert "missing" not in log


def test_demand_column_and_clock_match():
    assert caiso_fuel.demand_column(["day_ahead_forecast", "current_demand"]) == "current_demand"
    assert caiso_fuel.demand_column(["current_demand", "demand_response"]) == "current_demand"
    with pytest.raises(caiso_fuel.Stop):
        caiso_fuel.demand_column(["day_ahead_forecast"])
    labels = clock_labels()
    assert caiso_fuel.clock_of(labels + ["00:00"]) == caiso_fuel.clock_of(labels)


def stamped(days, shift_from, shifts):
    index = pd.date_range("2022-06-01 08:00", periods=24 * days, freq="h")
    date = caiso_fuel.local_start(index).normalize()
    truth = pd.Series(np.random.default_rng(42).normal(size=len(index) + 48),
                      index=pd.date_range(index[0] - pd.Timedelta(hours=24), periods=len(index) + 48, freq="h"))
    k = np.where(date < pd.Timestamp(shift_from), shifts[0], shifts[1])
    values = truth.reindex(index - pd.to_timedelta(k, unit="h")).to_numpy()
    return pd.Series(values, index=index), truth, date


def test_change_date_is_found_to_the_day_and_restamping_restores_the_clock():
    stamps, truth, date = stamped(40, "2022-06-15", (-1, 0))
    daily = caiso_fuel.daily_shift(stamps, truth, date)
    periods = caiso_fuel.periods_of(daily)
    assert [p["shift"] for p in periods] == [-1, 0]
    assert periods[1]["first_day"] == pd.Timestamp("2022-06-15")
    assert periods[1]["last_day_before"] == pd.Timestamp("2022-06-14")
    aligned = caiso_fuel.restamp(stamps, date, periods)
    assert aligned.index.is_unique
    correlations, _ = caiso_fuel.shift_correlations(aligned, truth)
    assert caiso_fuel.best_shift(correlations) == 0
    assert correlations[0] > 0.99


def test_isolated_odd_days_do_not_make_a_period():
    days = pd.date_range("2021-01-01", periods=30, freq="D")
    daily = pd.Series(0, index=days)
    daily.iloc[[5, 6, 20]] = 1
    assert [p["shift"] for p in caiso_fuel.periods_of(daily)] == [0]
    with pytest.raises(caiso_fuel.Stop):
        caiso_fuel.periods_of(pd.Series([0, 1] * 10, index=days[:20]))


def test_solar_weighted_time_gives_the_same_shift():
    index = pd.date_range("2022-06-01 08:00", periods=72, freq="h")
    hour = caiso_fuel.local_start(index).hour
    truth = pd.Series(np.clip(np.sin((hour - 6) / 12 * np.pi), 0, None) * 100, index=index)
    late = caiso_fuel.shift_series(truth, 1).reindex(index).fillna(0.0)
    found = caiso_fuel.solar_time_shift(late, truth, caiso_fuel.local_start(index).normalize())
    assert set(found) == {1}


def test_caiso_only_r_and_closure():
    index = pd.date_range("2024-07-01 08:00", periods=2, freq="h")
    caiso = pd.DataFrame({name: 1.0 for name in (*caiso_fuel.R_SUPPLY, *caiso_fuel.R_REST)}, index=index)
    caiso.loc[index[1], "other"] = np.nan
    demand = pd.DataFrame({"demand": [20.0, 20.0]}, index=index)
    out = caiso_fuel.caiso_r(caiso, demand)
    assert out["r_caiso_mw"].iloc[0] == 20.0 - 9
    assert out["closure_caiso_mw"].iloc[0] == 20.0 - 9 - 4
    assert out.iloc[1].isna().all()


def test_gas_screen_ranks_the_december_2023_step():
    index = pd.date_range("2023-06-01 08:00", "2024-10-01 06:00", freq="h")
    caiso = pd.DataFrame({"natural_gas": 90.0, "other": 10.0, "n_5min": 12}, index=index)
    caiso.loc[caiso_fuel.local_start(index) >= pd.Timestamp("2023-12-01"), "other"] = 30.0
    table, result = caiso_fuel.gas_screen(caiso)
    assert len(table) == 16
    assert result["n_changes"] == 15
    assert result["rank_abs"] == 1
    assert result["change_nov_to_dec_2023_pct_points"] == 15.0
    assert result["share_zero_every_month"] is False
    _, empty = caiso_fuel.gas_screen(caiso.assign(other=0.0))
    assert empty["share_zero_every_month"] is True
    assert empty["rank_abs"] is None


def frames(start, periods):
    index = pd.date_range(start, periods=periods, freq="h")
    caiso = pd.DataFrame(
        {
            "solar": 10.0,
            "wind": 5.0,
            "geothermal": 1.0,
            "biomass": 1.0,
            "biogas": 1.0,
            "small_hydro": 2.0,
            "large_hydro": 8.0,
            "nuclear": 4.0,
            "other": 0.0,
            "natural_gas": 30.0,
            "coal": 0.0,
            "imports": 12.0,
            "batteries": 0.0,
        },
        index=index,
    )
    demand = pd.DataFrame({"demand": 100.0}, index=index)
    eia = pd.DataFrame(
        {
            "demand": 90.0,
            "solar": 9.0,
            "wind": 5.0,
            "gas": 20.0,
            "hydro": 7.0,
            "nuclear": 4.0,
            "other": 3.0,
            "interchange": -15.0,
        },
        index=index,
    )
    return eia, caiso, demand


def test_term_differences_are_caiso_minus_eia():
    eia, caiso, demand = frames("2023-12-12 09:00", 48)
    differences = caiso_fuel.term_differences(eia, caiso, demand)
    assert differences.iloc[0].to_dict() == {
        "demand": 10.0,
        "solar": 1.0,
        "wind": 0.0,
        "natural_gas": 10.0,
        "hydro": 3.0,
        "nuclear": 0.0,
        "net_imports": -3.0,
    }
    split = caiso_fuel.differences_split(differences)
    assert len(split) == 14
    assert split[split["term"] == "demand"]["hours"].tolist() == [24, 24]


def test_r_comparison_drops_blank_other_and_uses_evening_hours():
    eia, caiso, demand = frames("2021-07-01 08:00", 24 * 10)
    demand["demand"] += np.arange(len(demand))
    eia["demand"] += np.arange(len(eia))
    eia.loc[eia.index[:24], "other"] = np.nan
    series = caiso_fuel.r_eia(eia, pd.Series(dtype=float), pd.DatetimeIndex([]))
    table = caiso_fuel.r_comparison(caiso_fuel.caiso_r(caiso, demand)["r_caiso_mw"], series)
    assert table["window"].tolist() == ["all", "17-21"]
    assert table["hours"].tolist() == [216, 36]
    assert table["median_caiso_minus_eia_mw"].tolist() == [6.0, 6.0]


def test_demand_response_is_blank_as_zero():
    day = datetime.date(2022, 7, 1)
    path = caiso_fuel.raw_path(day, "demand")
    path.parent.mkdir(parents=True)
    path.write_text("Time,Current demand,Demand response\n00:00,100,\n00:05,100,20\n01:00,100,\n")
    out = caiso_fuel.build_demand_response([datetime.date(2022, 6, 3), day])
    first = out.iloc[0]
    assert first["with_response"] == 110.0
    assert first["response"] == 10.0
    assert out.iloc[1]["response"] == 0.0


def test_agreement_limit_counts_cells_over_200():
    table = pd.DataFrame({"hour": [0, 1], "2019": [250.0, 0.0], "2021": [0.0, -201.0]})
    out = caiso_fuel.agreement_limit({term: table for term in caiso_fuel.D_RULE_TERMS})
    assert out["cells_over_limit"].tolist() == [2] * 5
    assert out["cells_over_limit_2020_2023"].tolist() == [1] * 5
    assert out["years_over_limit"].iloc[0] == "2019 2021"


def test_no_comments_or_docstrings():
    source = inspect.getsource(caiso_fuel)
    tokens = tokenize.generate_tokens(io.StringIO(source).readline)
    assert not [t for t in tokens if t.type == tokenize.COMMENT]
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef)):
            assert ast.get_docstring(node) is None
