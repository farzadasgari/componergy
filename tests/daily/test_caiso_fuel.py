import ast
import datetime
import inspect
import io
import socket
import tokenize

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


def test_no_comments_or_docstrings():
    source = inspect.getsource(caiso_fuel)
    tokens = tokenize.generate_tokens(io.StringIO(source).readline)
    assert not [t for t in tokens if t.type == tokenize.COMMENT]
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef)):
            assert ast.get_docstring(node) is None
