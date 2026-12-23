import ast
import base64
import datetime
import importlib.util
import io
import json
import socket
import tokenize
from pathlib import Path

import pytest

from componergy.daily import config
from componergy.daily.data import caiso_early_probe as probe_module
from componergy.daily.data import caiso_fuel, eia930

ROOT = Path(__file__).resolve().parents[2]
AGENT = "componergy-test (mailto:tester@example.test)"
ENVIRON = {"COMPONERGY_USER_AGENT": AGENT}
WATCH = (
    "07/15/2015\n"
    "Hourly Breakdown of Renewable Resources (MW)\n"
    "\tHour\t\tGEOTHERMAL\t\tSMALL HYDRO\n"
    "\t\t1\t\t987\t\t654\n"
    "\t\t2\t\t#VALUE!\t\t321\n"
    "Hourly Breakdown of Total Production by Resource Type (MW)\n"
    "\tHour\t\tRENEWABLES\t\tNUCLEAR\t\tTHERMAL\t\tIMPORTS\t\tHYDRO\n"
    "\t\t1\t\t7771\t\t7772\t\t7773\t\t7774\t\t7775\n"
)


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("network access in a test")

    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(config, "CAISO_EARLY_RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(config, "CAISO_EARLY_PROBE_LOG", tmp_path / "logs" / "probe.json")
    monkeypatch.setattr(config, "CAISO_EARLY_ROBOTS_LOG", tmp_path / "logs" / "robots.json")
    monkeypatch.setattr(config, "DOWNLOAD_MANIFEST_PATH", tmp_path / "manifest.json")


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
        return self.pages.get(url, FakeResponse(404))


def run(session):
    return probe_module.probe(environ=ENVIRON, session=session, sleep=lambda s: None)


def load_script():
    spec = importlib.util.spec_from_file_location("run_caiso_early_probe", ROOT / "scripts/daily/run_caiso_early_probe.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def readme_response():
    text = "Source: CAISO Renewables Watch, 2010-2018. Peak 12345 MW.\n"
    return FakeResponse(200, json.dumps({"content": base64.b64encode(text.encode()).decode()}).encode())


def test_robots_first_on_every_host_and_no_2026_request():
    session = FakeSession()
    result, made = run(session)
    seen = set()
    for url in session.urls:
        host = url.split("/")[2]
        if host not in seen:
            assert url == f"https://{host}/robots.txt"
            seen.add(host)
    assert seen == {"content.caiso.com", "www.caiso.com", "web.archive.org", "api.github.com"}
    assert not any("2026" in url for url in session.urls)
    assert made == len(session.urls) <= probe_module.MAX_REQUESTS
    assert result["routes"]["P1"]["status"] == "FAILED"
    assert len(result["routes"]["P1"]["results"]) == 2


def test_guard_refuses_2026():
    with pytest.raises(caiso_fuel.Stop):
        probe_module.check_url("https://content.caiso.com/x/20260715.txt")
    with pytest.raises(caiso_fuel.Stop):
        probe_module.p1_url(datetime.date(2026, 7, 15))
    with pytest.raises(caiso_fuel.Stop):
        probe_module.p2_url(datetime.date(2026, 7, 15), "demand")
    session = FakeSession()
    gate = probe_module.Gate(AGENT, session=session, sleep=lambda s: None)
    with pytest.raises(caiso_fuel.Stop):
        gate.fetch("https://content.caiso.com/x?to=20260101")
    assert not any("2026" in url for url in session.urls)


def test_disallow_and_unreadable_robots_close_without_data_requests():
    robots = {
        "content.caiso.com": FakeResponse(200, b"User-agent: *\nDisallow: /green/\n", {"Content-Type": "text/plain"}),
        "www.caiso.com": FakeResponse(403),
    }
    session = FakeSession(robots=robots)
    result, _ = run(session)
    assert result["routes"]["P1"]["status"] == "CLOSED"
    assert result["routes"]["P2"]["status"] == "CLOSED"
    assert [u for u in session.urls if "caiso.com/" in u and "cdx" not in u] == [
        "https://content.caiso.com/robots.txt",
        "https://www.caiso.com/robots.txt",
    ]


def test_a_refusal_ends_the_route():
    first = probe_module.p1_url(probe_module.P1_DATES[0])
    session = FakeSession(pages={first: FakeResponse(403)})
    result, _ = run(session)
    assert result["routes"]["P1"]["status"] == "CLOSED"
    assert sum(u.startswith("https://content.caiso.com/green") for u in session.urls) == 1


def test_no_value_is_printed_or_logged(capsys):
    pages = {probe_module.p1_url(day): FakeResponse(200, WATCH.encode()) for day in probe_module.P1_DATES}
    pages[probe_module.p2_url(probe_module.P2_DATES[0], "fuelsource")] = FakeResponse(
        200, b"Time,Natural Gas,Imports\n00:00,8881,8882\n00:05,,8883\n"
    )
    pages[probe_module.README_URL] = readme_response()
    result, made = run(FakeSession(pages=pages))
    load_script().report(result, made)
    text = capsys.readouterr().out + config.CAISO_EARLY_PROBE_LOG.read_text()
    for value in ("987", "654", "321", "7771", "7775", "8881", "8883", "12345"):
        assert value not in text.replace(AGENT, "").split('"requests"')[0]
    assert result["routes"]["P1"]["status"] == "OPEN"
    assert result["routes"]["P3"]["status"] == "NOT RUN"
    structure = result["routes"]["P1"]["results"][0]["structure"]
    assert all(structure["categories_present"].values())
    assert structure["sections"][0]["rows"] == 2
    assert structure["sections"][0]["non_numeric_cells"] == {"GEOTHERMAL": 1, "SMALL HYDRO": 0}
    assert result["routes"]["P2"]["results"][0]["structure"]["sections"][0]["non_numeric_cells"] == {
        "Natural Gas": 1,
        "Imports": 0,
    }


def test_archive_counts_distinct_summer_dates():
    text = "\n".join(
        f"http://content.caiso.com/green/renewrpt/{stamp}_DailyRenewablesWatch.txt"
        for stamp in ("20140601", "20140601", "20140930", "20141001", "20220701")
    )
    counts = probe_module.summer_counts(text)
    assert counts["2014"] == 2
    assert sum(counts.values()) == 2


def test_request_limit_and_finished_run_is_not_repeated():
    eia930.write_json({"requests": [{}] * probe_module.MAX_REQUESTS}, config.CAISO_EARLY_PROBE_LOG)
    session = FakeSession()
    run(session)
    assert session.urls == []
    again, made = run(session)
    assert made == 0 and session.urls == []


@pytest.mark.parametrize(
    "relative",
    [
        "src/componergy/daily/data/caiso_early_probe.py",
        "scripts/daily/run_caiso_early_probe.py",
        "tests/daily/test_caiso_early_probe.py",
    ],
)
def test_no_comments_or_docstrings(relative):
    source = (ROOT / relative).read_text(encoding="utf-8")
    tokens = tokenize.generate_tokens(io.StringIO(source).readline)
    assert not [t for t in tokens if t.type == tokenize.COMMENT]
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            assert ast.get_docstring(node) is None
