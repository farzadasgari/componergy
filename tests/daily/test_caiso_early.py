import ast
import datetime
import importlib.util
import io
import json
import socket
import tokenize
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from componergy.daily import config
from componergy.daily.data import caiso_early, caiso_fuel, eia930

ROOT = Path(__file__).resolve().parents[2]
AGENT = "componergy-test (mailto:tester@example.test)"
ENVIRON = {"COMPONERGY_USER_AGENT": AGENT}
HEADER = "\tHour\t\tRENEWABLES\t\tNUCLEAR\t\tTHERMAL\t\tIMPORTS\t\tHYDRO\t\t"
ORIGINAL = "http://content.caiso.com/green/renewrpt/{ymd}_DailyRenewablesWatch.txt"


def watch_text(day, rows=None, header=HEADER):
    rows = rows if rows is not None else [f"\t\t{h}\t\t{h}1\t\t{h}2\t\t{h}3\t\t{h}4\t\t{h}5" for h in range(1, 25)]
    top = "Hourly Breakdown of Renewable Resources (MW)\n\tHour\t\tGEOTHERMAL\t\tSMALL HYDRO\n\t\t1\t\t9\t\t8\n"
    title = "Hourly Breakdown of Total Production by Resource Type (MW)\n"
    return f"{day:%m/%d/%Y}\n{top}{title}{header}\n" + "\n".join(rows) + "\n"


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("network access in a test")

    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)
    raw = tmp_path / "raw"
    monkeypatch.setattr(config, "CAISO_EARLY_RAW_DIR", raw)
    monkeypatch.setattr(config, "CAISO_EARLY_ARCHIVE_DIR", raw / "archive")
    monkeypatch.setattr(config, "CAISO_EARLY_GITHUB_DIR", raw / "github")
    monkeypatch.setattr(config, "CAISO_EARLY_LISTING_PATH", raw / "listing.txt")
    monkeypatch.setattr(config, "CAISO_EARLY_CAPTURES_PATH", raw / "captures.txt")
    monkeypatch.setattr(config, "S1J_ROBOTS_LOG", tmp_path / "logs" / "robots.json")
    monkeypatch.setattr(config, "S1J_DOWNLOAD_LOG", tmp_path / "logs" / "download.json")
    monkeypatch.setattr(config, "DOWNLOAD_MANIFEST_PATH", tmp_path / "manifest.json")
    monkeypatch.setattr(config, "INDICES_DAILY_PATH", tmp_path / "indices.csv")
    monkeypatch.setattr(config, "OUTCOMES_DAILY_PATH", tmp_path / "outcomes_daily.csv")
    monkeypatch.setattr(config, "OUTCOMES_EARLY_PATH", tmp_path / "outcomes_early.csv")
    monkeypatch.setattr(config, "S1J_CHECKS_LOG", tmp_path / "logs" / "checks.json")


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
    def __init__(self, pages=None, robots=None):
        self.pages = pages or {}
        self.robots = robots or {}
        self.urls = []

    def get(self, url, headers=None, stream=None, timeout=None, allow_redirects=None):
        self.urls.append(url)
        if url.endswith("/robots.txt"):
            return self.robots.get(url.split("/")[2], FakeResponse(404))
        page = self.pages.get(url, FakeResponse(404))
        return page.pop(0) if isinstance(page, list) else page


DAYS = [datetime.date(year, 7, 15) for year in range(2010, 2016)] + [datetime.date(2012, 6, 1)]


def stamp_of(day):
    return f"{day + datetime.timedelta(days=2):%Y%m%d}120000"


def replay(day):
    return caiso_early.REPLAY_URL.format(stamp=stamp_of(day), original=ORIGINAL.format(ymd=f"{day:%Y%m%d}"))


def site(days=DAYS, text=watch_text):
    listing = "\n".join(ORIGINAL.format(ymd=f"{day:%Y%m%d}") for day in days)
    config.CAISO_EARLY_LISTING_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.CAISO_EARLY_LISTING_PATH.write_text(listing)
    captures = "\n".join(f"{stamp_of(day)} {ORIGINAL.format(ymd=f'{day:%Y%m%d}')}" for day in days)
    pages = {caiso_early.CDX_URL: FakeResponse(200, captures.encode())}
    for day in days:
        pages[replay(day)] = FakeResponse(200, text(day).encode())
    for name in caiso_early.GITHUB_FILES:
        pages[caiso_early.GITHUB_URL.format(name=name)] = FakeResponse(200, b"a,b\n1,2\n")
    return pages


def run(session, waits=None):
    sleep = (lambda s: None) if waits is None else waits.append
    return caiso_early.download(environ=ENVIRON, session=session, sleep=sleep, clock=lambda: 0.0)


def test_robots_first_gate_before_bulk_and_resume():
    session = FakeSession(site())
    waits = []
    coverage = run(session, waits)
    seen = set()
    for url in session.urls:
        host = url.split("/")[2]
        if host not in seen:
            assert url == f"https://{host}/robots.txt"
            seen.add(host)
    assert seen == {"web.archive.org", "raw.githubusercontent.com"}
    bulk = session.urls.index(replay(datetime.date(2012, 6, 1)))
    assert all(session.urls.index(replay(day)) < bulk for day in caiso_early.gate_days())
    assert min(waits) >= caiso_early.MIN_SECONDS
    assert coverage["on_disk"].sum() == len(DAYS)
    entries = json.loads(config.DOWNLOAD_MANIFEST_PATH.read_text())
    watch = [e for e in entries if e.get("capture_timestamp")]
    assert len(watch) == len(DAYS) and all(len(e["sha256"]) == 64 for e in watch)
    again = FakeSession(site())
    run(again)
    assert again.urls == []


def test_structure_gate_stops_before_the_bulk_download():
    session = FakeSession(site(text=lambda day: watch_text(day, header="\tHour\t\tTHERMAL\t\tIMPORTS")))
    with pytest.raises(caiso_fuel.Stop, match="structure gate"):
        run(session)
    assert replay(datetime.date(2012, 6, 1)) not in session.urls
    assert not any("githubusercontent" in url for url in session.urls)


def test_guard_refuses_2026():
    with pytest.raises(caiso_fuel.Stop):
        caiso_early.check_url("https://web.archive.org/web/20260101000000id_/x")
    with pytest.raises(caiso_fuel.Stop):
        caiso_early.watch_path(datetime.date(2026, 7, 15))
    with pytest.raises(caiso_fuel.Stop):
        caiso_early.read_captures(f"20260105000000 {ORIGINAL.format(ymd='20150715')}")
    with pytest.raises(caiso_fuel.Stop):
        caiso_early.parse_watch(watch_text(datetime.date(2026, 7, 15)))
    caiso_early.check_url("https://web.archive.org/web/20150720262026id_/x")


def test_capture_choice():
    day = datetime.date(2012, 6, 1)
    captures = [("20120601230000", "a"), ("20130101000000", "b"), ("20120602000000", "c")]
    assert caiso_early.choose_capture(day, captures) == ("20120602000000", "c")
    assert caiso_early.choose_capture(day, [("20120601010000", "a"), ("20120601230000", "b")])[1] == "b"


@pytest.mark.parametrize("host", ["web.archive.org"])
def test_disallow_closes_the_route(host):
    session = FakeSession(site(), robots={host: FakeResponse(200, b"User-agent: *\nDisallow: /\n")})
    with pytest.raises(caiso_early.Refused):
        run(session)
    assert session.urls == [f"https://{host}/robots.txt"]


def test_403_closes_the_route_for_later_runs():
    pages = site()
    pages[caiso_early.CDX_URL] = FakeResponse(403)
    with pytest.raises(caiso_early.Refused):
        run(FakeSession(pages))
    again = FakeSession(site())
    with pytest.raises(caiso_early.Refused):
        run(again)
    assert again.urls == []


def test_429_waits_retries_and_then_closes():
    pages = site()
    pages[caiso_early.CDX_URL] = [FakeResponse(429, headers={"Retry-After": "7"}), pages[caiso_early.CDX_URL]]
    waits = []
    run(FakeSession(pages), waits)
    assert 7 in waits
    config.CAISO_EARLY_CAPTURES_PATH.unlink()
    pages[caiso_early.CDX_URL] = FakeResponse(429)
    session = FakeSession(pages)
    waits = []
    with pytest.raises(caiso_early.Refused):
        run(session, waits)
    assert session.urls.count(caiso_early.CDX_URL) == caiso_early.RETRIES + 1
    assert waits.count(caiso_early.DEFAULT_WAIT) == caiso_early.RETRIES
    assert "web.archive.org" in eia930.read_json(config.S1J_DOWNLOAD_LOG)["closed"]


@pytest.mark.parametrize("day", [datetime.date(2015, 3, 8), datetime.date(2015, 11, 1), datetime.date(2015, 7, 15)])
def test_parser_bad_cells_missing_hour_and_dst_dates(day):
    rows = [f"\t\t{h}\t\t1\t\t2\t\t3\t\t4\t\t5" for h in range(1, 25) if h != 3]
    rows[0] = "\t\t1\t\t1\t\t2\t\t#VALUE!\t\t4\t\t5"
    rows[1] = "\t\t2\t\t1\t\t2\t\t4\t\t5"
    parsed = caiso_early.parse_watch(watch_text(day, rows))
    values = parsed["values"]
    assert parsed["date"] == day and parsed["rows"] == 23
    assert list(values.index) == list(range(1, 25))
    assert values.loc[3].isna().all() and values.loc[2].isna().all()
    assert values["thermal"].isna().sum() == 3 and values["imports"].isna().sum() == 2
    assert parsed["non_numeric"]["thermal"] == 2 and parsed["non_numeric"]["imports"] == 1
    assert parsed["rows_with_other_cell_count"] == 1
    assert values.loc[4, "imports"] == 4.0
    assert "23 rows" in caiso_early.structure_problem(parsed)


def synthetic_hourly(first, last, seed):
    index = caiso_early.season_days(first, last)
    stamps = pd.DatetimeIndex([day + pd.Timedelta(hours=h) for day in index for h in range(24)])
    rng = np.random.default_rng(seed)
    data = {name: rng.integers(1000, 9000, len(stamps)).astype(float) for name in caiso_early.RESOURCES}
    return pd.DataFrame(data, index=stamps)


def github_csv(frame, path):
    out = frame.rename(columns=str.upper)
    out.insert(0, "HOUR", frame.index.hour + 1)
    out.insert(0, "DATE", frame.index.strftime("%Y%m%d"))
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    return path


def inputs(shift=1, offset=50.0, slope=0.0):
    github = synthetic_hourly(2010, 2019, 1)
    archive = github[github.index.year <= 2015]
    supply = caiso_early.shifted(github["thermal"] + github["imports"], shift)
    supply = supply[supply.index.year >= 2018]
    days = caiso_early.season_days(2018, 2019)
    heat = pd.Series(np.random.default_rng(2).normal(30, 3, len(days)), index=days)
    evening = caiso_early.evening_values(caiso_early.shifted(github["thermal"] + github["imports"], shift), days)
    supply_evening = evening - offset - slope * heat
    net_imports = caiso_early.shifted(archive["imports"], shift + 3)
    return archive, github, supply, supply_evening, heat, net_imports


def test_github_table_parsing_duplicates_and_guard(tmp_path):
    frame = synthetic_hourly(2016, 2016, 3)
    path = github_csv(frame, tmp_path / "g.csv")
    lines = path.read_text().splitlines()
    changed = lines[2].split(",")
    changed[-3] = "1.5"
    bad = lines[3].split(",")
    bad[-2] = "#VALUE!"
    lines[3] = ",".join(bad)
    path.write_text("\n".join([*lines, lines[1], ",".join(changed)]) + "\n")
    values, counts, table = caiso_early.load_github(path)
    assert counts == {"unreadable_rows": 0, "exact_duplicates": 1, "conflicting_hours": 1}
    assert values.iloc[1].isna().all() and not values.iloc[0].isna().any()
    assert values.isna().sum().sum() == len(caiso_early.RESOURCES) + 1
    assert table["hours"].sum() == len(values)
    github_csv(frame.set_axis(frame.index + pd.DateOffset(years=10)), path)
    with pytest.raises(caiso_fuel.Stop):
        caiso_early.load_github(path)


def test_imputed_dates_are_masked():
    frame = synthetic_hourly(2017, 2017, 4)
    frame = pd.concat([frame, frame.iloc[:24].set_axis(pd.date_range("2017-03-12", periods=24, freq="h"))])
    masked = caiso_early.mask_imputed(frame)
    assert masked.loc["2017-03-12"].isna().all().all()
    assert masked.isna().all(axis=1).sum() == 24


def test_evening_needs_all_five_hours_of_both_terms():
    frame = synthetic_hourly(2015, 2015, 5)
    frame.loc["2015-06-01 17:00", "imports"] = np.nan
    frame.loc["2015-06-02 22:00", "thermal"] = np.nan
    table = caiso_early.evening_table(frame, caiso_early.season_days(2015, 2015))
    assert np.isnan(table.loc["2015-06-01", "R_early"]) and not np.isnan(table.loc["2015-06-01", "thermal"])
    expected = (frame["thermal"] + frame["imports"]).loc["2015-06-02 17:00":"2015-06-02 21:00"].mean()
    assert table.loc["2015-06-02", "R_early"] == pytest.approx(expected)


@pytest.mark.parametrize("shift", [-1, 0, 1])
def test_checks_recover_the_clock_and_gates(shift):
    result = caiso_early.evaluate(*inputs(shift=shift))
    assert result["hour_shift"] == shift
    assert list(result["K3"]["best_shift"]) == [0] * 12 and result["K3"]["share_shift0"].min() == 1.0
    assert result["K4"]["median_abs_mw"].tolist() == pytest.approx([50.0, 50.0])
    assert abs(result["K5"]["slope_mw_per_c"]) < 1e-6 and result["K5"]["days"] == 244
    assert result["K6"]["best_shift"] == 3 and result["K6"]["median_abs_difference_mw"] == 0.0
    assert all(result["gates"][name] for name in ("J1", "J2", "J3", "J4", "J6"))
    early = result["outcomes"]
    assert set(early["source"]) == {caiso_early.ARCHIVE_SOURCE, caiso_early.GITHUB_SOURCE}
    assert len(early) == 8 * 122
    assert list(early.columns) == ["date", "source", "R_early", *caiso_early.KEPT_COLUMNS]


def test_failed_link_drops_github_years_and_gates_report_it():
    archive, github, supply, supply_evening, heat, net_imports = inputs(offset=300.0, slope=60.0)
    archive = archive.copy()
    archive.loc[archive.index.year == 2012, "thermal"] += 5.0
    result = caiso_early.evaluate(archive, github, supply, supply_evening, heat, net_imports)
    assert not result["gates"]["J1"] and not result["gates"]["J3"] and not result["gates"]["J4"]
    assert result["K5"]["slope_mw_per_c"] == pytest.approx(60.0)
    assert set(result["outcomes"]["source"]) == {caiso_early.ARCHIVE_SOURCE}
    assert result["summers"].set_index("year").loc[2016, "enters"] == False
    assert result["gates"]["J6"]


def test_heat_loader_reads_only_date_and_h1(monkeypatch):
    config.INDICES_DAILY_PATH.write_text("date,H1,D1\n2018-06-01,30.5,1\n")
    seen = {}
    real = pd.read_csv

    def spy(path, **kwargs):
        seen.update(kwargs)
        return real(path, **kwargs)

    monkeypatch.setattr(pd, "read_csv", spy)
    heat = caiso_early.load_heat()
    assert seen["usecols"] == ["date", "H1"]
    assert heat.tolist() == [30.5]


def test_archive_loader_counts_and_second_build_is_identical(monkeypatch):
    archive, github, supply, supply_evening, heat, net_imports = inputs()
    day = datetime.date(2015, 7, 15)
    path = caiso_early.watch_path(day)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(watch_text(day))
    other = caiso_early.watch_path(datetime.date(2015, 7, 16))
    other.write_text(watch_text(day))
    loaded, counts = caiso_early.load_archive()
    assert len(loaded) == 24 and loaded.index[0] == pd.Timestamp("2015-07-15 00:00")
    assert counts.set_index("year").loc[2015, "files"] == 2
    assert counts.set_index("year").loc[2015, "wrong_date"] == 1
    spec = importlib.util.spec_from_file_location("run_caiso_early", ROOT / "scripts/daily/run_caiso_early.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    monkeypatch.setattr(config, "ensure_dirs", lambda: None)
    monkeypatch.setattr(
        caiso_early,
        "build",
        lambda: {
            **caiso_early.evaluate(archive, github, supply, supply_evening, heat, net_imports),
            "archive_counts": counts,
            "github_counts": {},
            "github_bad": counts,
        },
    )
    config.OUTCOMES_DAILY_PATH.write_text("date\n")
    _, _, first = runner.run()
    written = config.OUTCOMES_EARLY_PATH.read_bytes()
    _, _, second = runner.run()
    assert first is None and second is True
    assert config.OUTCOMES_EARLY_PATH.read_bytes() == written
    assert config.OUTCOMES_DAILY_PATH.read_text() == "date\n"


@pytest.mark.parametrize(
    "relative",
    [
        "src/componergy/daily/data/caiso_early.py",
        "scripts/daily/run_caiso_early_download.py",
        "scripts/daily/run_caiso_early.py",
        "tests/daily/test_caiso_early.py",
    ],
)
def test_no_comments_or_docstrings(relative):
    source = (ROOT / relative).read_text(encoding="utf-8")
    tokens = tokenize.generate_tokens(io.StringIO(source).readline)
    assert not [t for t in tokens if t.type == tokenize.COMMENT]
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            assert ast.get_docstring(node) is None
