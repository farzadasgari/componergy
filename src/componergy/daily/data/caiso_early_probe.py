import base64
import datetime
import hashlib
import json
import os
import re
import time

from componergy.daily import config
from componergy.daily.data import atomic, caiso_fuel, eia930, fetch

MAX_REQUESTS = 40
FORBIDDEN_YEAR = "2026"
REFUSALS = (401, 403, 429)
SUMMER_YEARS = tuple(range(2010, 2022))
SUMMER_DAYS = 122
P1_DATES = tuple(datetime.date(year, 7, 15) for year in range(2010, 2019))
P2_DATES = tuple(datetime.date(year, 7, 15) for year in (2015, 2016, 2017))
P1_URL = "https://content.caiso.com/green/renewrpt/{ymd}_DailyRenewablesWatch.txt"
CDX_URL = (
    "https://web.archive.org/cdx/search/cdx?url=content.caiso.com/green/renewrpt/"
    "&matchType=prefix&filter=statuscode:200&collapse=urlkey&fl=original&to=20251231"
)
ARCHIVE_TERMS_URL = "https://archive.org/about/terms.php"
REPO = "dlevonian/california_renewables"
REPO_URL = f"https://api.github.com/repos/{REPO}"
TREE_URL = f"{REPO_URL}/git/trees/HEAD?recursive=1"
README_URL = f"{REPO_URL}/readme"
CATEGORIES = {
    "thermal": ("thermal", "natural gas"),
    "imports": ("imports",),
    "hydro": ("hydro", "large hydro"),
    "nuclear": ("nuclear",),
    "renewables": ("renewables",),
}
HOUR_LABEL = re.compile(r"\d{1,2}(:\d{2})?$")
NUMBER = re.compile(r"-?(\d+(\.\d*)?|\.\d+)([eE][-+]?\d+)?$")
README_TERMS = re.compile(r"(?i)source|caiso|renewables ?watch|licen|since|through|\b20[0-2]\d\b")


class Refused(caiso_fuel.Stop):
    pass


class Gate(caiso_fuel.Gate):
    def __init__(self, user_agent, session=None, sleep=time.sleep, clock=time.monotonic):
        super().__init__(
            user_agent, session=session, sleep=sleep, clock=clock, log_path=config.CAISO_EARLY_PROBE_LOG
        )
        self.hosts = eia930.read_json(config.CAISO_EARLY_ROBOTS_LOG)
        self.closed = {}

    def _save(self):
        eia930.write_json(self.hosts, config.CAISO_EARLY_ROBOTS_LOG)

    def _send(self, url):
        check_url(url)
        if requests_so_far() >= MAX_REQUESTS:
            raise caiso_fuel.Stop(f"request limit of {MAX_REQUESTS} reached")
        return super()._send(url)

    def fetch(self, url):
        host = caiso_fuel.host_of(url)
        if host in self.closed:
            raise Refused(self.closed[host])
        try:
            self.check_host(host)
            decision = self.decide(url)
        except caiso_fuel.Stop as exc:
            self.closed[host] = f"robots not readable: {exc}"
            raise Refused(self.closed[host])
        if not decision["allowed"]:
            raise Refused(f"robots.txt disallows {url}: {decision['rule']}")
        response = self.get(url)
        if response["status"] in REFUSALS:
            self.closed[host] = f"HTTP {response['status']} from {host}"
            raise Refused(self.closed[host])
        return response


def check_url(url):
    if FORBIDDEN_YEAR in url:
        raise caiso_fuel.Stop(f"request refused, it names {FORBIDDEN_YEAR}: {url}")
    return url


def requests_so_far():
    return len(eia930.read_json(config.CAISO_EARLY_PROBE_LOG).get("requests", []))


def p1_url(day):
    return check_url(P1_URL.format(ymd=caiso_fuel.check_date(day).strftime("%Y%m%d")))


def p2_url(day, kind):
    return check_url(caiso_fuel.history_url(day, kind))


def obtain(gate, url, filename, allow_html=False):
    response = gate.fetch(url)
    status = response["status"]
    if status != 200:
        return status, None
    body = response["body"]
    headers = {key.lower(): value for key, value in response["headers"].items()}
    is_html = "html" in headers.get("content-type", "").lower() or body.lstrip().startswith(b"<")
    if not body.strip() or (is_html and not allow_html):
        return status, None
    path = config.CAISO_EARLY_RAW_DIR / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    tmp_path.write_bytes(body)
    os.replace(tmp_path, path)
    fetch.record(
        {
            "name": f"caiso early probe {filename}",
            "url": url,
            "destination": fetch._repo_relative(path),
            "bytes": len(body),
            "sha256": hashlib.sha256(body).hexdigest(),
            "downloaded_at": eia930._now_utc(),
            "etag": headers.get("etag"),
            "last_modified": headers.get("last-modified"),
        }
    )
    return status, path


def decode(path):
    raw = path.read_bytes()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16")
    return raw.decode("utf-8-sig", errors="replace")


def mask(text):
    return re.sub(r"\d", "#", text)


def categories_present(columns):
    names = {column.lower().replace("_", " ").strip() for column in columns}
    return {key: any(alias in names for alias in aliases) for key, aliases in CATEGORIES.items()}


def labelling(labels):
    if not labels:
        return "none"
    if all(":" in label for label in labels):
        return "clock time"
    if all(label.isdigit() for label in labels):
        return "integer hour"
    return "mixed"


def section_summary(title, columns, rows):
    labels = [row[0] for row in rows]
    counts = {}
    for position, column in enumerate(columns, start=1):
        counts[column] = sum(1 for row in rows if position >= len(row) or not NUMBER.match(row[position]))
    return {
        "title": title,
        "columns": columns,
        "rows": len(rows),
        "first_hour_label": labels[0] if labels else None,
        "last_hour_label": labels[-1] if labels else None,
        "labelling": labelling(labels),
        "rows_with_other_cell_count": sum(1 for row in rows if len(row) != len(columns) + 1),
        "non_numeric_cells": counts,
    }


def describe_watch(path):
    sections = []
    title, columns, rows = None, None, []
    for line in decode(path).splitlines():
        tokens = [token for token in re.split(r"\t+|\s{2,}", line.strip()) if token]
        if not tokens:
            continue
        if tokens[0].lower() == "hour":
            if columns is not None:
                sections.append(section_summary(title, columns, rows))
                title = None
            columns, rows = [mask(token) for token in tokens[1:]], []
        elif columns is not None and HOUR_LABEL.match(tokens[0]):
            rows.append(tokens)
        elif len(tokens) == 1 and re.search(r"[A-Za-z]{3}", tokens[0]):
            if columns is not None:
                sections.append(section_summary(title, columns, rows))
                columns, rows = None, []
            title = mask(tokens[0])
    if columns is not None:
        sections.append(section_summary(title, columns, rows))
    every = [column for section in sections for column in section["columns"]]
    return {"sections": sections, "categories_present": categories_present(every)}


def describe_csv(path):
    lines = [line for line in decode(path).splitlines() if line.strip()]
    columns = [mask(column.strip()) for column in lines[0].split(",")][1:]
    rows = [[cell.strip() for cell in line.split(",")] for line in lines[1:]]
    summary = section_summary(None, columns, rows)
    for key in ("first_hour_label", "last_hour_label"):
        if summary[key] is not None and not HOUR_LABEL.match(summary[key]):
            summary[key] = mask(summary[key])
    hours = {row[0].split(":")[0] for row in rows if HOUR_LABEL.match(row[0])}
    summary["distinct_hours"] = len(hours)
    return {"sections": [summary], "categories_present": categories_present(columns)}


def route_status(obtained, refusal):
    if refusal:
        return "CLOSED"
    return "OPEN" if obtained else "FAILED"


def attempt(gate, url, filename, allow_html=False):
    try:
        status, path = obtain(gate, url, filename, allow_html)
    except Refused as exc:
        return {"url": url, "status": None, "error": str(exc)}, None, str(exc)
    except caiso_fuel.Stop as exc:
        return {"url": url, "status": None, "error": str(exc)}, None, None
    return {"url": url, "status": status, "file": None if path is None else fetch._repo_relative(path)}, path, None


def finish_route(results, obtained, refusal):
    return {"status": route_status(obtained, refusal), "reason": refusal, "results": results}


def route_p1(gate):
    results, obtained, refusal = [], 0, None
    for index, day in enumerate(P1_DATES):
        if index == 2 and not obtained:
            break
        url = p1_url(day)
        result, path, refusal = attempt(gate, url, f"{day:%Y%m%d}_DailyRenewablesWatch.txt")
        result["date"] = day.isoformat()
        if path is not None:
            obtained += 1
            result["structure"] = describe_watch(path)
        results.append(result)
        if refusal:
            break
    return finish_route(results, obtained, refusal)


def route_p2(gate):
    results, obtained, refusal = [], 0, None
    for day in P2_DATES:
        for kind in ("fuelsource", "demand"):
            result, path, refusal = attempt(gate, p2_url(day, kind), f"todays_outlook/{day:%Y%m%d}_{kind}.csv")
            result["date"] = day.isoformat()
            result["kind"] = kind
            if path is not None:
                obtained += 1
                result["structure"] = describe_csv(path)
            results.append(result)
            if refusal:
                return finish_route(results, obtained, refusal)
    return finish_route(results, obtained, refusal)


def summer_counts(text):
    dates = set()
    for stamp in re.findall(r"(?i)/(\d{8})_DailyRenewablesWatch\.txt", text):
        try:
            day = datetime.datetime.strptime(stamp, "%Y%m%d").date()
        except ValueError:
            continue
        if day.year in SUMMER_YEARS and day.month in config.SEASON_MONTHS:
            dates.add(day)
    return {str(year): sum(1 for day in dates if day.year == year) for year in SUMMER_YEARS}


def route_p3(gate):
    result, path, refusal = attempt(gate, CDX_URL, "archive_cdx_listing.txt")
    route = finish_route([result], path is not None, refusal)
    route["terms_url"] = ARCHIVE_TERMS_URL
    if path is not None:
        route["distinct_summer_dates_of_122"] = summer_counts(decode(path))
    return route


def readme_lines(payload):
    text = base64.b64decode(payload.get("content", "")).decode("utf-8", errors="replace")
    lines = []
    for line in text.splitlines():
        if README_TERMS.search(line):
            line = re.sub(r"\d[\d,.]*(?=\s*(?:[kMG]W|%))", "#", line)
            line = re.sub(r"\d+[,.]\d+|\d{5,}(?![\d_])", "#", line)
            lines.append(line.strip()[:300])
    return lines[:30]


def route_p4(gate):
    results, obtained, refusal = [], 0, None
    route = {}
    for url, filename in ((REPO_URL, "github_repo.json"), (TREE_URL, "github_tree.json"), (README_URL, "github_readme.json")):
        result, path, refusal = attempt(gate, url, filename)
        results.append(result)
        if path is not None:
            obtained += 1
            payload = json.loads(decode(path))
            if url == REPO_URL:
                route["licence"] = (payload.get("license") or {}).get("spdx_id")
                route["description"] = payload.get("description")
            elif url == TREE_URL:
                route["files"] = [
                    {"path": item["path"], "bytes": item.get("size")}
                    for item in payload.get("tree", [])
                    if item.get("type") == "blob"
                ]
                route["tree_truncated"] = payload.get("truncated")
            else:
                route["readme_lines"] = readme_lines(payload)
        if refusal:
            break
    return {**finish_route(results, obtained, refusal), **route}


def probe(environ=None, session=None, sleep=time.sleep):
    log = eia930.read_json(config.CAISO_EARLY_PROBE_LOG)
    if log.get("status") == "STOP for review":
        return log, 0
    gate = Gate(caiso_fuel.user_agent_from_env(environ), session=session, sleep=sleep)
    routes = {"P1": route_p1(gate), "P2": route_p2(gate)}
    if routes["P1"]["status"] == "OPEN":
        routes["P3"] = {"status": "NOT RUN", "reason": "P1 is open", "results": []}
    else:
        routes["P3"] = route_p3(gate)
    routes["P4"] = route_p4(gate)
    report = {
        "task": "S1i",
        "status": "STOP for review",
        "routes": routes,
        "robots": {
            host: {
                "status": entry["status"],
                "crawl_delay": entry["crawl_delay"],
                "decisions": [{k: d[k] for k in ("url", "allowed", "rule")} for d in entry["decisions"]],
            }
            for host, entry in gate.hosts.items()
        },
        "requests": eia930.read_json(config.CAISO_EARLY_PROBE_LOG).get("requests", []),
    }
    atomic.write_text(json.dumps(report, indent=2) + "\n", config.CAISO_EARLY_PROBE_LOG)
    return report, len(gate.client.requests)
