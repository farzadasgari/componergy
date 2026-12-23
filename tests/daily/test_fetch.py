import hashlib
import json
import socket
import threading

import pytest
import requests

from componergy.daily import config
from componergy.daily.data import fetch


class FakeResponse:
    def __init__(self, status_code=200, body=b"", headers=None):
        self.status_code = status_code
        self.body = body
        self.headers = headers or {}
        self.closed = False

    @property
    def content(self):
        return self.body

    def iter_content(self, chunk_size=1):
        for start in range(0, len(self.body), 7):
            yield self.body[start : start + 7]

    def close(self):
        self.closed = True


@pytest.fixture(autouse=True)
def gate(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("real network access in a test")

    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setenv(fetch.USER_AGENT_ENV, "componergy-test (test@example.test)")
    monkeypatch.setattr(fetch, "_ROBOTS_CACHE", {})


@pytest.fixture
def no_sleep(monkeypatch):
    monkeypatch.setattr(fetch.time, "sleep", lambda seconds: None)


@pytest.fixture
def manifest(tmp_path, monkeypatch):
    path = tmp_path / "docs" / "download_manifest.json"
    monkeypatch.setattr(config, "DOWNLOAD_MANIFEST_PATH", path)
    return path


def install(monkeypatch, responses, robots_response=None, robots_calls=None):
    calls = []
    queue = list(responses)

    def fake_get(url, params=None, headers=None, stream=None, timeout=None, allow_redirects=True):
        if url.endswith("/robots.txt"):
            if robots_calls is not None:
                robots_calls.append({"url": url, "headers": headers})
            if isinstance(robots_response, Exception):
                raise robots_response
            return robots_response or FakeResponse(404)
        calls.append({"url": url, "params": params, "headers": headers, "stream": stream})
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(requests, "get", fake_get)
    return calls


def test_successful_download(tmp_path, monkeypatch, no_sleep):
    body = b"hello world" * 10
    calls = install(
        monkeypatch,
        [FakeResponse(200, body, {"ETag": "abc", "Last-Modified": "Mon"})],
    )
    destination = tmp_path / "raw" / "file.bin"
    entry = fetch.fetch_file("https://example.test/f", destination, params={"a": "1"})
    assert destination.read_bytes() == body
    assert not (tmp_path / "raw" / "file.bin.tmp").exists()
    assert entry["sha256"] == hashlib.sha256(body).hexdigest()
    assert entry["bytes"] == len(body)
    assert entry["etag"] == "abc"
    assert entry["last_modified"] == "Mon"
    assert entry["url"] == "https://example.test/f?a=1"
    assert entry["name"] == "file.bin"
    assert entry["downloaded_at"].endswith("+00:00")
    assert calls[0]["headers"]["User-Agent"] == "componergy-test (test@example.test)"
    assert calls[0]["stream"] is True


def test_retry_after_503(tmp_path, monkeypatch, no_sleep):
    calls = install(monkeypatch, [FakeResponse(503), FakeResponse(200, b"ok")])
    destination = tmp_path / "f.bin"
    entry = fetch.fetch_file("https://example.test/f", destination)
    assert len(calls) == 2
    assert destination.read_bytes() == b"ok"
    assert entry["bytes"] == 2


def test_retry_after_connection_error_and_429(tmp_path, monkeypatch, no_sleep):
    calls = install(
        monkeypatch,
        [requests.ConnectionError("boom"), FakeResponse(429), FakeResponse(200, b"ok")],
    )
    fetch.fetch_file("https://example.test/f", tmp_path / "f.bin")
    assert len(calls) == 3


def test_retries_exhausted(tmp_path, monkeypatch, no_sleep):
    install(monkeypatch, [FakeResponse(500)] * 3)
    destination = tmp_path / "f.bin"
    with pytest.raises(requests.HTTPError):
        fetch.fetch_file("https://example.test/f", destination, retries=2)
    assert not destination.exists()
    assert not (tmp_path / "f.bin.tmp").exists()


def test_404_raises(tmp_path, monkeypatch, no_sleep):
    calls = install(monkeypatch, [FakeResponse(404)])
    with pytest.raises(fetch.DatasetNotAvailableError):
        fetch.fetch_file("https://example.test/missing", tmp_path / "f.bin")
    assert len(calls) == 1
    assert not (tmp_path / "f.bin").exists()


def test_other_4xx_raises(tmp_path, monkeypatch, no_sleep):
    calls = install(monkeypatch, [FakeResponse(403)])
    with pytest.raises(requests.HTTPError):
        fetch.fetch_file("https://example.test/f", tmp_path / "f.bin")
    assert len(calls) == 1


def test_second_call_skips_download(tmp_path, monkeypatch, no_sleep):
    body = b"payload"
    calls = install(monkeypatch, [FakeResponse(200, body)])
    destination = tmp_path / "f.bin"
    first = fetch.fetch_file("https://example.test/f", destination)
    second = fetch.fetch_file("https://example.test/f", destination)
    assert len(calls) == 1
    assert second["sha256"] == first["sha256"] == hashlib.sha256(body).hexdigest()
    assert second["bytes"] == len(body)


def test_force_redownloads(tmp_path, monkeypatch, no_sleep):
    calls = install(monkeypatch, [FakeResponse(200, b"one"), FakeResponse(200, b"two")])
    destination = tmp_path / "f.bin"
    fetch.fetch_file("https://example.test/f", destination)
    entry = fetch.fetch_file("https://example.test/f", destination, force=True)
    assert len(calls) == 2
    assert destination.read_bytes() == b"two"
    assert entry["sha256"] == hashlib.sha256(b"two").hexdigest()


def make_entry(destination, sha, stamp="2026-01-01T00:00:00+00:00"):
    return {
        "name": "f",
        "url": "https://example.test/f",
        "destination": destination,
        "bytes": 1,
        "sha256": sha,
        "downloaded_at": stamp,
        "etag": None,
        "last_modified": None,
    }


def test_record_upserts_one_entry_per_destination(manifest):
    fetch.record(make_entry("data/a", "s1"))
    fetch.record(make_entry("data/a", "s1", "2027-01-01T00:00:00+00:00"))
    fetch.record(make_entry("data/b", "s2"))
    entries = json.loads(manifest.read_text())
    assert [e["destination"] for e in entries] == ["data/a", "data/b"]
    assert entries[0]["downloaded_at"] == "2026-01-01T00:00:00+00:00"
    assert not manifest.with_name(manifest.name + ".tmp").exists()


def test_record_replaces_changed_sha(manifest):
    fetch.record(make_entry("data/a", "s1"))
    fetch.record(make_entry("data/a", "s2"))
    entries = json.loads(manifest.read_text())
    assert len(entries) == 1
    assert entries[0]["sha256"] == "s2"


def test_record_thread_safe(manifest):
    threads = [
        threading.Thread(target=fetch.record, args=(make_entry(f"data/{i % 5}", "s"),))
        for i in range(20)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    entries = json.loads(manifest.read_text())
    assert sorted(e["destination"] for e in entries) == [f"data/{i}" for i in range(5)]


def test_fetch_and_record_twice_keeps_one_entry(tmp_path, manifest, monkeypatch, no_sleep):
    install(monkeypatch, [FakeResponse(200, b"payload")])
    destination = tmp_path / "f.bin"
    fetch.fetch_and_record("https://example.test/f", destination)
    before = manifest.read_text()
    fetch.fetch_and_record("https://example.test/f", destination)
    assert manifest.read_text() == before
    assert len(json.loads(before)) == 1


DENY = b"User-agent: *\nDisallow: /private\n"


def test_robots_fetched_once_per_host_and_404_allows(tmp_path, monkeypatch, no_sleep, caplog):
    robots_calls = []
    calls = install(monkeypatch, [FakeResponse(200, b"a"), FakeResponse(200, b"b")], robots_calls=robots_calls)
    with caplog.at_level("INFO", logger=fetch.__name__):
        fetch.fetch_file("https://example.test/a", tmp_path / "a")
        fetch.fetch_file("https://example.test/b", tmp_path / "b")
    assert [c["url"] for c in robots_calls] == ["https://example.test/robots.txt"]
    assert len(calls) == 2
    assert "robots allowed https://example.test/a" in caplog.text


def test_disallowed_path_raises_without_request_or_retry(tmp_path, monkeypatch, no_sleep):
    calls = install(monkeypatch, [], robots_response=FakeResponse(200, DENY))
    with pytest.raises(fetch.RobotsError, match="disallows"):
        fetch.fetch_file("https://example.test/private/f", tmp_path / "f")
    assert calls == []
    assert not (tmp_path / "f").exists()


def test_redirect_to_disallowed_path_is_refused(tmp_path, monkeypatch, no_sleep):
    calls = install(
        monkeypatch,
        [FakeResponse(302, headers={"Location": "/private/f"})],
        robots_response=FakeResponse(200, DENY),
    )
    with pytest.raises(fetch.RobotsError):
        fetch.fetch_file("https://example.test/f", tmp_path / "f")
    assert len(calls) == 1


def test_allowed_redirect_is_followed(tmp_path, monkeypatch, no_sleep):
    calls = install(monkeypatch, [FakeResponse(302, headers={"Location": "/g"}), FakeResponse(200, b"ok")])
    fetch.fetch_file("https://example.test/f", tmp_path / "f")
    assert [c["url"] for c in calls] == ["https://example.test/f", "https://example.test/g"]
    assert (tmp_path / "f").read_bytes() == b"ok"


@pytest.mark.parametrize(
    "robots_response",
    [FakeResponse(500), FakeResponse(403), FakeResponse(200, b"<html></html>"), requests.ConnectionError("boom")],
)
def test_unreadable_robots_refuses(tmp_path, monkeypatch, no_sleep, robots_response):
    calls = install(monkeypatch, [], robots_response=robots_response)
    with pytest.raises(fetch.RobotsError):
        fetch.fetch_file("https://example.test/f", tmp_path / "f")
    assert calls == []


def test_unset_user_agent_raises_before_any_request(tmp_path, monkeypatch, no_sleep):
    robots_calls = []
    calls = install(monkeypatch, [], robots_calls=robots_calls)
    monkeypatch.delenv(fetch.USER_AGENT_ENV)
    with pytest.raises(fetch.RobotsError, match="not set"):
        fetch.fetch_file("https://example.test/f", tmp_path / "f")
    assert calls == [] and robots_calls == []
