import socket

import pytest

from componergy.daily.data import robots

AGENT = "componergy-daily (contact: a@example.test)"


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("network access in a test")

    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


def allowed(text, path, agent=AGENT):
    return robots.decide(text, agent, "https://example.test" + path)["allowed"]


def test_wildcard_inside_path():
    text = "User-agent: *\nDisallow: /*archive/\n"
    assert not allowed(text, "/a/archive/x")
    assert allowed(text, "/a/current/x")


def test_dollar_anchor():
    text = "User-agent: *\nDisallow: /*.pdf$\n"
    assert not allowed(text, "/a/b.pdf")
    assert allowed(text, "/a/b.pdf?x=1")
    assert allowed(text, "/a/b.pdfx")


def test_longest_match_wins():
    text = "User-agent: *\nDisallow: /data/\nAllow: /data/public/\n"
    assert allowed(text, "/data/public/f")
    assert not allowed(text, "/data/private/f")
    reverse = "User-agent: *\nAllow: /data/\nDisallow: /data/private/\n"
    assert not allowed(reverse, "/data/private/f")


def test_allow_wins_a_tie():
    text = "User-agent: *\nDisallow: /data/\nAllow: /data/\n"
    assert allowed(text, "/data/f")


def test_no_match_is_allowed():
    result = robots.decide("User-agent: *\nDisallow: /x/\n", AGENT, "https://example.test/y")
    assert result["allowed"]
    assert result["rule"] is None


def test_group_selection_and_fallback():
    text = "User-agent: *\nDisallow: /\n\nUser-agent: Componergy-Daily\nDisallow: /private/\n"
    assert allowed(text, "/open")
    assert not allowed(text, "/private/a")
    assert not allowed(text, "/open", agent="other-bot")


def test_consecutive_agents_share_a_group():
    text = "User-agent: a-bot\nUser-agent: *\nSitemap: https://example.test/s\nDisallow: /x\n"
    assert not allowed(text, "/x")


def test_crawl_delay_parsed():
    assert robots.crawl_delay("User-agent: *\nCrawl-delay: 10\n", AGENT) == 10.0
    assert robots.crawl_delay("User-agent: *\nDisallow: /x\n", AGENT) is None


def test_empty_file_allows():
    assert allowed("", "/anything")
    assert allowed("User-agent: *\nDisallow:\n", "/anything")
