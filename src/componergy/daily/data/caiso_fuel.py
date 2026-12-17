import datetime
import hashlib
import json
import os
import time
from urllib.parse import urljoin, urlsplit

import requests

from componergy.daily import config
from componergy.daily.data import eia930, fetch, robots

HOSTS = ("www.caiso.com", "content.caiso.com")
LAST_ALLOWED_DATE = datetime.date(2025, 12, 31)
PROBE_DATE = datetime.date(2020, 7, 15)
USER_AGENT_ENV = eia930.USER_AGENT_ENV
MAX_REDIRECTS = 3
REDIRECTS = (301, 302, 303, 307, 308)
OUTLOOK_HISTORY_URL = "https://www.caiso.com/outlook/history/{ymd}/fuelsource.csv"
FINDINGS = {
    "todays_outlook": {
        "found": True,
        "url_template": OUTLOOK_HISTORY_URL,
        "evidence": [
            "https://www.caiso.com/todays-outlook/supply loads https://www.caiso.com/theme/js/outlook/outlook.js",
            "outlook.js: historyDir is /outlook/history/, the supply trend chart reads <historyDir>YYYYMMDD/fuelsource.csv",
        ],
        "time_zone": "PT (page header of https://www.caiso.com/todays-outlook/supply); DST handling not stated",
        "interval": "5-minute average (supply trend description); whether a label is the start or end is not stated",
        "units": "MW (chart axis in outlook.js; not written in the file header)",
        "notices": [
            "Effective Dec. 13, 2023, the natural gas tracking methodology changed; earlier data not comparable",
            "Prior to Feb. 01, 2023 battery data includes battery storage and all hybrids, including wind and solar parts",
        ],
    },
    "renewables_watch": {
        "found": False,
        "discontinued": "2021-12-01",
        "reason": "no link to the text or CSV files on the CAISO pages checked",
        "unapproved_lead": "third-party code cites content.caiso.com/green/renewrpt/YYYYMMDD_DailyRenewablesWatch.txt; not requested",
        "notices": ["2020-12-21 CAISO notice: reports reposted with corrected wind and solar totals"],
    },
}


class Stop(Exception):
    pass


def check_date(day):
    if day > LAST_ALLOWED_DATE:
        raise Stop(f"date {day.isoformat()} is after {LAST_ALLOWED_DATE.isoformat()}")
    return day


def user_agent_from_env(environ=None):
    environ = os.environ if environ is None else environ
    try:
        return eia930.checked_user_agent(environ.get(USER_AGENT_ENV))
    except eia930.Stop:
        raise Stop(f"set {USER_AGENT_ENV} to a componergy product name with a contact address")


def host_of(url):
    parts = urlsplit(url)
    if parts.scheme != "https" or not parts.netloc:
        raise Stop(f"not an https URL: {url}")
    return parts.netloc


class Gate:
    def __init__(self, user_agent, session=None, sleep=time.sleep, clock=time.monotonic):
        self.client = eia930.Client(user_agent, session=session, sleep=sleep, clock=clock)
        self.hosts = eia930.read_json(config.CAISO_ROBOTS_LOG)

    def _save(self):
        eia930.write_json(self.hosts, config.CAISO_ROBOTS_LOG)

    def _log_request(self):
        log = eia930.read_json(config.CAISO_PROBE_LOG)
        log.setdefault("requests", []).append(dict(self.client.requests[-1]))
        eia930.write_json(log, config.CAISO_PROBE_LOG)

    def _send(self, url):
        try:
            response = self.client.get(url)
        except requests.RequestException as exc:
            self._log_request()
            raise Stop(f"request failed for {url}: {type(exc).__name__}")
        self._log_request()
        return response

    def _redirect_target(self, url, response):
        location = response.headers.get("Location")
        response.close()
        if not location:
            raise Stop(f"redirect without a Location header: {url}")
        target = urljoin(url, location)
        if host_of(target) != host_of(url):
            raise Stop(f"cross-host redirect from {url} to {target}")
        return target

    def _apply_delay(self, entry):
        if entry["crawl_delay"] is not None:
            self.client.delay = max(self.client.delay, entry["crawl_delay"])

    def _fetch_robots(self, host):
        url = f"https://{host}/robots.txt"
        for _ in range(MAX_REDIRECTS + 1):
            response = self._send(url)
            if response.status_code not in REDIRECTS:
                return url, response
            url = self._redirect_target(url, response)
        raise Stop(f"{host}: too many redirects for robots.txt")

    def check_host(self, host):
        if host in self.hosts:
            self._apply_delay(self.hosts[host])
            return self.hosts[host]
        url, response = self._fetch_robots(host)
        status = response.status_code
        body = eia930._body_of(response) if status == 200 else b""
        content_type = response.headers.get("Content-Type", "")
        response.close()
        if status not in (200, 404):
            raise Stop(f"{host}: robots.txt returned HTTP {status}")
        text = body.decode("utf-8", errors="replace")
        if status == 200 and ("html" in content_type.lower() or text.lstrip().startswith("<")):
            raise Stop(f"{host}: robots.txt is an HTML page, not a robots file")
        entry = {
            "url": url,
            "status": status,
            "content_type": content_type,
            "bytes": len(body),
            "sha256": hashlib.sha256(body).hexdigest(),
            "crawl_delay": robots.crawl_delay(text, self.client.user_agent),
            "checked_at": eia930._now_utc(),
            "text": text,
            "decisions": [],
        }
        self.hosts[host] = entry
        self._save()
        self._apply_delay(entry)
        return entry

    def decide(self, url):
        entry = self.check_host(host_of(url))
        decision = robots.decide(entry["text"], self.client.user_agent, url)
        if all(seen["url"] != url for seen in entry["decisions"]):
            entry["decisions"].append(decision)
            self._save()
        return decision

    def get(self, url):
        for _ in range(MAX_REDIRECTS + 1):
            decision = self.decide(url)
            if not decision["allowed"]:
                raise Stop(f"robots.txt disallows {url}: {decision['rule']}")
            response = self._send(url)
            status = response.status_code
            if status in REDIRECTS:
                url = self._redirect_target(url, response)
                continue
            body = eia930._body_of(response) if status == 200 else b""
            headers = dict(response.headers)
            response.close()
            return {"url": url, "status": status, "headers": headers, "body": body}
        raise Stop(f"too many redirects: {url}")


def history_url(day):
    return OUTLOOK_HISTORY_URL.format(ymd=check_date(day).strftime("%Y%m%d"))


def raw_path(day):
    return config.CAISO_RAW_DIR / "todays_outlook" / f"{check_date(day):%Y%m%d}_fuelsource.csv"


def is_cached(path):
    if not path.is_file():
        return False
    entry = eia930.manifest_entries().get(fetch._repo_relative(path))
    return entry is not None and entry.get("sha256") == fetch._sha256_of(path)


def fetch_day(gate, day):
    url = history_url(day)
    path = raw_path(day)
    response = gate.get(url)
    if response["status"] != 200:
        raise Stop(f"{url}: HTTP {response['status']}")
    body = response["body"]
    headers = {key.lower(): value for key, value in response["headers"].items()}
    if "html" in headers.get("content-type", "").lower() or body.lstrip().startswith(b"<"):
        raise Stop(f"{url}: returned an HTML page, not a CSV file")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    tmp_path.write_bytes(body)
    os.replace(tmp_path, path)
    fetch.record(
        {
            "name": f"caiso todays outlook fuelsource {day.isoformat()}",
            "url": url,
            "destination": fetch._repo_relative(path),
            "bytes": len(body),
            "sha256": hashlib.sha256(body).hexdigest(),
            "downloaded_at": eia930._now_utc(),
            "etag": headers.get("etag"),
            "last_modified": headers.get("last-modified"),
        }
    )


def clock_minutes(label):
    hours, minutes = label.strip().split(":")[:2]
    return int(hours) * 60 + int(minutes)


def describe(path):
    lines = [line for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    labels = [line.split(",", 1)[0].strip() for line in lines[1:]]
    minutes = [clock_minutes(label) for label in labels]
    return {
        "header_line": lines[0],
        "columns": [column.strip() for column in lines[0].split(",")],
        "data_rows": len(labels),
        "first_time_label": labels[0],
        "last_time_label": labels[-1],
        "label_steps_minutes": sorted({after - before for before, after in zip(minutes, minutes[1:])}),
    }


def probe(environ=None, session=None, sleep=time.sleep):
    path = raw_path(PROBE_DATE)
    requests_made = 0
    if not is_cached(path):
        gate = Gate(user_agent_from_env(environ), session=session, sleep=sleep)
        try:
            fetch_day(gate, PROBE_DATE)
        finally:
            requests_made = len(gate.client.requests)
    log = eia930.read_json(config.CAISO_PROBE_LOG)
    hosts = eia930.read_json(config.CAISO_ROBOTS_LOG)
    report = {
        "task": "S1g",
        "phase": "P",
        "status": "STOP for review",
        "routes": FINDINGS,
        "probe": {"date": PROBE_DATE.isoformat(), "file": fetch._repo_relative(path), **describe(path)},
        "robots": {
            host: {
                "status": entry["status"],
                "sha256": entry["sha256"],
                "crawl_delay": entry["crawl_delay"],
                "decisions": [{k: d[k] for k in ("url", "allowed", "rule")} for d in entry["decisions"]],
            }
            for host, entry in hosts.items()
        },
        "requests": log.get("requests", []),
    }
    if json.dumps(report, sort_keys=True) != json.dumps(log, sort_keys=True):
        eia930.write_json(report, config.CAISO_PROBE_LOG)
    return report, requests_made
