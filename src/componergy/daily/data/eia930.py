import contextlib
import csv
import datetime
import hashlib
import json
import os
import re
import shutil
import time
from urllib.parse import urljoin, urlsplit

import numpy as np
import pandas as pd
import requests

from componergy.daily import config
from componergy.daily.data import atomic, fetch, robots

HOST = "www.eia.gov"
ROBOTS_URL = "https://www.eia.gov/robots.txt"
BASE_URL = "https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/"
DIRECTORY_URL = BASE_URL

ALLOWLIST = (
    "EIA930_BALANCE_2015_Jul_Dec.csv",
    "EIA930_BALANCE_2016_Jan_Jun.csv",
    "EIA930_BALANCE_2016_Jul_Dec.csv",
    "EIA930_BALANCE_2017_Jan_Jun.csv",
    "EIA930_BALANCE_2017_Jul_Dec.csv",
    "EIA930_BALANCE_2018_Jan_Jun.csv",
    "EIA930_BALANCE_2018_Jul_Dec.csv",
    "EIA930_BALANCE_2019_Jan_Jun.csv",
    "EIA930_BALANCE_2019_Jul_Dec.csv",
    "EIA930_BALANCE_2020_Jan_Jun.csv",
    "EIA930_BALANCE_2020_Jul_Dec.csv",
    "EIA930_BALANCE_2021_Jan_Jun.csv",
    "EIA930_BALANCE_2021_Jul_Dec.csv",
    "EIA930_BALANCE_2022_Jan_Jun.csv",
    "EIA930_BALANCE_2022_Jul_Dec.csv",
    "EIA930_BALANCE_2023_Jan_Jun.csv",
    "EIA930_BALANCE_2023_Jul_Dec.csv",
    "EIA930_BALANCE_2024_Jan_Jun.csv",
    "EIA930_BALANCE_2024_Jul_Dec.csv",
    "EIA930_BALANCE_2025_Jan_Jun.csv",
    "EIA930_BALANCE_2025_Jul_Dec.csv",
)

assert len(ALLOWLIST) == 21
assert ALLOWLIST[0] == "EIA930_BALANCE_2015_Jul_Dec.csv"
assert ALLOWLIST[-1] == "EIA930_BALANCE_2025_Jul_Dec.csv"
assert not any("2026" in name for name in ALLOWLIST)

RELEASED_FILES = ("EIA930_BALANCE_2026_Jan_Jun.csv", "EIA930_BALANCE_2026_Jul_Dec.csv")
_RELEASE = {"open": False}

LAST_ALLOWED_DATE = pd.Timestamp("2025-12-31")
CISO_CODE = "CISO"
MIN_DELAY_SECONDS = 2.0
RETRIES = 5
BACKOFF = 2.0
TIMEOUT = 120
MAX_REDIRECTS = 3
DISK_MARGIN = 1024**3
CHUNK_ROWS = 200000
TOTAL = "total"
USER_AGENT_ENV = "COMPONERGY_USER_AGENT"

EXACT_ROLES = {
    "ba_code": "Balancing Authority",
    "data_date": "Data Date",
    "hour_number": "Hour Number",
    "local_time": "Local Time at End of Hour",
    "utc_time": "UTC Time at End of Hour",
}
FAMILY_ROLES = {
    "demand": "Demand (MW)",
    "net_generation": "Net Generation (MW)",
    "interchange": "Total Interchange (MW)",
}
SOURCE_PREFIX = "net generation (mw) from "
FAMILIES = ("base", "adjusted", "imputed")
FUEL_WORDS = ("stor", "batter", "pump", "hydro", "other", "unknown", "gas", "solar", "wind", "nuclear", "coal", "oil")
FLAG_WORDS = ("flag", "anomal", "quality")

WINDOW_START = pd.Period("2023-06", freq="M")
WINDOW_END = pd.Period("2024-05", freq="M")
BREAK_BEFORE = pd.Period("2023-11", freq="M")
BREAK_AFTER = pd.Period("2023-12", freq="M")

TABLE_COLUMNS = {
    "eia930_schema.csv": ["file", "n_columns", "header_sha256", "columns"],
    "eia930_schema_by_file.csv": ["column", *ALLOWLIST],
    "eia930_coverage_by_halfyear.csv": [
        "file",
        "first_utc",
        "last_utc",
        "hours_expected",
        "rows",
        "duplicated_utc",
        "missing_hours",
        "missing_runs",
        "longest_run_hours",
        "unparseable_utc",
    ],
    "eia930_column_coverage.csv": [
        "column",
        "file",
        "present",
        "rows",
        "non_blank_share",
        "unparseable_cells",
        "first_utc_nonblank",
    ],
    "eia930_flag_columns.csv": ["column", "family", "file", "present", "non_blank_share"],
    "eia930_closure_by_halfyear.csv": [
        "family",
        "identity",
        "file",
        "rows_used",
        "n_source_columns",
        "median_abs_error_mw",
        "p95_abs_error_mw",
        "p99_abs_error_mw",
        "max_abs_error_mw",
        "median_abs_error_pct_demand",
    ],
    "eia930_forecast.csv": ["column", "file", "non_blank_share", "first_utc_nonblank"],
    "eia930_dst_rowcounts.csv": ["record", "data_date", "rows_per_date", "n_dates"],
    "eia930_break_screen.csv": [
        "series",
        "family",
        "unit",
        "columns_used",
        "change_nov_to_dec_2023",
        "rank_abs",
        "n_changes",
        "status",
    ],
    "eia930_closure_window.csv": ["family", "identity", "month", "hours", "median_abs_error_mw"],
}


class HoldoutViolation(Exception):
    pass


class Stop(Exception):
    pass


@contextlib.contextmanager
def release_summer_2026():
    _RELEASE["open"] = True
    try:
        yield
    finally:
        _RELEASE["open"] = False


def is_released(day):
    return _RELEASE["open"] and pd.Timestamp(config.V26_FIRST) <= pd.Timestamp(day).normalize() <= pd.Timestamp(config.V26_LAST)


def assert_allowed(name):
    released = _RELEASE["open"] and name in RELEASED_FILES
    if not isinstance(name, str) or not (name in ALLOWLIST or released):
        raise HoldoutViolation(f"not on the EIA-930 allow-list: {name!r}")
    return name


def phase_gate(phase):
    if phase == "explore":
        return
    if phase != "confirm":
        raise HoldoutViolation(f"unknown phase: {phase!r}")
    if config.PREREG_HASH is None:
        raise HoldoutViolation("confirm phase refused: PREREG_HASH is None")
    if not config.PREREG_PATH.is_file():
        raise HoldoutViolation("confirm phase refused: PREREG.md is missing")
    if hashlib.sha256(config.PREREG_PATH.read_bytes()).hexdigest() != config.PREREG_HASH:
        raise HoldoutViolation("confirm phase refused: PREREG.md does not match PREREG_HASH")
    raise NotImplementedError("extending the allow-list is a Stage 4 task")


def raw_path(name):
    return config.EIA930_RAW_DIR / assert_allowed(name)


def url_of(name):
    return BASE_URL + assert_allowed(name)


def write_table(table, frame):
    declared = TABLE_COLUMNS.get(table)
    if declared is None:
        raise ValueError(f"table has no declared columns: {table}")
    if sorted(map(str, frame.columns)) != sorted(declared):
        extra = sorted(set(map(str, frame.columns)) - set(declared))
        missing = sorted(set(declared) - set(map(str, frame.columns)))
        raise ValueError(f"{table}: undeclared columns {extra}; missing columns {missing}")
    atomic.write_csv(frame[declared], config.OUT_TABLES / table, index=False)


def _now_utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def write_json(payload, path):
    atomic.write_text(json.dumps(payload, indent=2) + "\n", path)


def read_json(path):
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def checked_user_agent(user_agent):
    user_agent = (user_agent or "").strip()
    if not user_agent.lower().startswith("componergy") or "@" not in user_agent:
        raise Stop(
            f"the fetch layer User-Agent '{fetch.USER_AGENT}' carries no contact address; "
            f"pass --user-agent or set {USER_AGENT_ENV} with a project name and contact"
        )
    return user_agent


class Client:
    def __init__(self, user_agent, session=None, sleep=time.sleep, clock=time.monotonic):
        self.user_agent = user_agent
        self.session = session or requests.Session()
        self.sleep = sleep
        self.clock = clock
        self.delay = MIN_DELAY_SECONDS
        self.last = None
        self.requests = []

    def get(self, url):
        if self.last is not None:
            wait = self.delay - (self.clock() - self.last)
            if wait > 0:
                self.sleep(wait)
        entry = {"url": url, "at": _now_utc(), "status": None}
        self.requests.append(entry)
        try:
            response = self.session.get(
                url,
                headers={"User-Agent": self.user_agent, "Accept-Encoding": "identity"},
                stream=True,
                timeout=TIMEOUT,
                allow_redirects=False,
            )
        finally:
            self.last = self.clock()
        entry["status"] = response.status_code
        return response


def _body_of(response):
    return b"".join(response.iter_content(chunk_size=fetch.CHUNK_BYTES))


def check_robots(client):
    try:
        response = client.get(ROBOTS_URL)
        status = response.status_code
        body = _body_of(response) if status == 200 else b""
        last_modified = response.headers.get("Last-Modified")
        content_type = response.headers.get("Content-Type", "")
        response.close()
    except requests.RequestException as exc:
        write_json(
            {"url": ROBOTS_URL, "status": None, "error": str(exc), "user_agent": client.user_agent},
            config.EIA930_ROBOTS_LOG,
        )
        raise Stop(f"robots.txt request failed: {exc}")
    text = body.decode("utf-8", errors="replace")
    digest = hashlib.sha256(body).hexdigest()
    urls = [url_of(name) for name in ALLOWLIST] + [DIRECTORY_URL]
    decisions = [robots.decide(text, client.user_agent, url) for url in urls]
    record = {
        "url": ROBOTS_URL,
        "status": status,
        "last_modified": last_modified,
        "content_type": content_type,
        "bytes": len(body),
        "sha256": digest,
        "user_agent": client.user_agent,
        "checked_at": _now_utc(),
        "crawl_delay": robots.crawl_delay(text, client.user_agent),
        "text": text,
        "decisions": decisions if status in (200, 404) else [],
    }
    write_json(record, config.EIA930_ROBOTS_LOG)
    if status not in (200, 404):
        raise Stop(f"robots.txt returned HTTP {status}; no data request made")
    if status == 200 and ("html" in content_type.lower() or text.lstrip().startswith("<")):
        raise Stop("robots.txt returned an HTML page, not a readable robots file")
    fetch.record(
        {
            "name": "eia.gov robots.txt",
            "url": ROBOTS_URL,
            "destination": fetch._repo_relative(config.EIA930_ROBOTS_LOG),
            "bytes": len(body),
            "sha256": digest,
            "downloaded_at": record["checked_at"],
            "etag": None,
            "last_modified": last_modified,
        }
    )
    blocked = [d for d in decisions[: len(ALLOWLIST)] if not d["allowed"]]
    if blocked:
        raise Stop(f"robots.txt disallows {len(blocked)} of 21 files; matched rule: {blocked[0]['rule']}")
    if record["crawl_delay"] is not None:
        client.delay = max(MIN_DELAY_SECONDS, record["crawl_delay"])
    return record


def manifest_entries():
    path = config.DOWNLOAD_MANIFEST_PATH
    if not path.exists():
        return {}
    return {e.get("destination"): e for e in json.loads(path.read_text(encoding="utf-8"))}


def is_cached(name, entries=None):
    path = raw_path(name)
    if not path.is_file():
        return False
    entries = manifest_entries() if entries is None else entries
    entry = entries.get(fetch._repo_relative(path))
    return entry is not None and entry.get("sha256") == fetch._sha256_of(path)


def _redirect_target(name, url, response, robots_record, client):
    location = response.headers.get("Location")
    if not location:
        raise Stop(f"{name}: redirect without a Location header")
    target = urljoin(url, location)
    parts = urlsplit(target)
    if parts.scheme != "https" or parts.netloc != HOST:
        raise Stop(f"{name}: redirected to another host or scheme: {parts.scheme}://{parts.netloc}")
    if parts.path.rsplit("/", 1)[-1] != name or parts.query:
        raise Stop(f"{name}: redirected to a different file: {target}")
    if not robots.decide(robots_record["text"], client.user_agent, target)["allowed"]:
        raise Stop(f"{name}: robots.txt disallows the redirect target {target}")
    return target


def download_one(name, client, robots_record):
    destination = raw_path(name)
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = destination.with_name(destination.name + ".tmp")
    url = url_of(name)
    if not robots.decide(robots_record["text"], client.user_agent, url)["allowed"]:
        raise Stop(f"{name}: robots.txt disallows the request")
    attempt = 0
    redirects = 0
    error = None
    while attempt <= RETRIES:
        if attempt:
            client.sleep(BACKOFF ** (attempt - 1))
        assert_allowed(name)
        try:
            response = client.get(url)
        except (requests.ConnectionError, requests.Timeout) as exc:
            error = str(exc)
            attempt += 1
            continue
        try:
            status = response.status_code
            if status in (301, 302, 303, 307, 308):
                redirects += 1
                if redirects > MAX_REDIRECTS:
                    raise Stop(f"{name}: too many redirects")
                url = _redirect_target(name, url, response, robots_record, client)
                attempt = 0
                continue
            if status == 429 or status >= 500:
                error = f"HTTP {status}"
                attempt += 1
                continue
            if status != 200:
                raise Stop(f"{name}: HTTP {status}")
            if "html" in response.headers.get("Content-Type", "").lower():
                raise Stop(f"{name}: HTTP 200 returned an HTML page, not the CSV file")
            length = response.headers.get("Content-Length")
            length = int(length) if length is not None else None
            if shutil.disk_usage(destination.parent).free < 2 * (length or 0) + DISK_MARGIN:
                raise Stop(f"{name}: not enough free disk space")
            digest = hashlib.sha256()
            size = 0
            try:
                with open(tmp_path, "wb") as handle:
                    for chunk in response.iter_content(chunk_size=fetch.CHUNK_BYTES):
                        handle.write(chunk)
                        digest.update(chunk)
                        size += len(chunk)
            except (
                requests.ConnectionError,
                requests.Timeout,
                requests.exceptions.ChunkedEncodingError,
            ) as exc:
                error = str(exc)
                attempt += 1
                continue
            if length is not None and size != length:
                error = f"received {size} bytes, expected {length}"
                attempt += 1
                continue
            os.replace(tmp_path, destination)
            entry = {
                "name": name,
                "url": url_of(name),
                "destination": fetch._repo_relative(destination),
                "bytes": size,
                "sha256": digest.hexdigest(),
                "downloaded_at": _now_utc(),
                "etag": response.headers.get("ETag"),
                "last_modified": response.headers.get("Last-Modified"),
            }
            fetch.record(entry)
            return entry
        finally:
            response.close()
    if tmp_path.exists():
        tmp_path.unlink()
    raise Stop(f"{name}: failed after {RETRIES + 1} attempts ({error})")


def download(user_agent, session=None, sleep=time.sleep, log=None):
    entries = manifest_entries()
    pending = [name for name in ALLOWLIST if not is_cached(name, entries)]
    if not pending:
        return {"requests": [], "downloaded": [], "robots": read_json(config.EIA930_ROBOTS_LOG)}
    client = Client(checked_user_agent(user_agent), session=session, sleep=sleep)
    if log is not None:
        log["user_agent"] = client.user_agent
    try:
        robots_record = check_robots(client)
        for name in pending:
            download_one(name, client, robots_record)
    finally:
        if log is not None:
            log["requests"].extend(client.requests)
    return {"requests": client.requests, "downloaded": pending, "robots": robots_record}


def read_header(name):
    path = raw_path(name)
    with open(path, "r", encoding="utf-8-sig", errors="replace", newline="") as handle:
        line = handle.readline()
    line = line.rstrip("\r\n")
    columns = next(csv.reader([line]), [])
    return line, columns


def schema(names=ALLOWLIST):
    headers = {}
    rows = []
    for name in names:
        line, columns = read_header(name)
        if len(set(columns)) != len(columns) or any(not c.strip() for c in columns):
            raise Stop(f"{name}: header has empty or repeated column names")
        headers[name] = columns
        rows.append(
            {
                "file": name,
                "n_columns": len(columns),
                "header_sha256": hashlib.sha256(line.encode("utf-8")).hexdigest(),
                "columns": "|".join(columns),
            }
        )
    union = union_columns(headers)
    presence = pd.DataFrame({"column": union})
    for name in ALLOWLIST:
        present = set(headers.get(name, []))
        presence[name] = [int(c in present) for c in union]
    return headers, pd.DataFrame(rows), presence


def union_columns(headers):
    seen = {}
    for columns in headers.values():
        for column in columns:
            seen.setdefault(column, None)
    return list(seen)


def family_of(column):
    low = column.lower()
    if "adjusted" in low:
        return "adjusted"
    if "imputed" in low:
        return "imputed"
    return "base"


def is_source(column):
    return column.lower().startswith(SOURCE_PREFIX)


def match_role(columns, expected):
    wanted = expected.lower()
    exact = [c for c in columns if c.strip().lower() == wanted]
    if len(exact) == 1:
        return exact[0], exact
    partial = [c for c in columns if wanted in c.lower()]
    if not exact and len(partial) == 1:
        return partial[0], partial
    return None, exact or partial


def resolve_file(columns):
    roles = {}
    candidates = {}
    for role, expected in EXACT_ROLES.items():
        roles[role], candidates[role] = match_role(columns, expected)
    forecast = [c for c in columns if "forecast" in c.lower()]
    roles["forecast"] = forecast[0] if len(forecast) == 1 else None
    candidates["forecast"] = forecast
    families = {}
    for family in FAMILIES:
        members = [c for c in columns if family_of(c) == family]
        others = [c for c in members if not is_source(c) and "forecast" not in c.lower()]
        item = {"sources": [c for c in members if is_source(c)]}
        for role, expected in FAMILY_ROLES.items():
            item[role], candidates[f"{family}.{role}"] = match_role(others, expected)
        families[family] = item
    roles["families"] = families
    roles["candidates"] = candidates
    return roles


def family_problem(item):
    missing = [role for role in FAMILY_ROLES if item[role] is None]
    if not item["sources"]:
        missing.append("source columns")
    return ", ".join(missing)


def resolve_roles(headers):
    return {name: resolve_file(columns) for name, columns in headers.items()}


def check_required_roles(roles):
    for name, item in roles.items():
        missing = [r for r in ("ba_code", "utc_time") if item[r] is None]
        if item["local_time"] is None and (item["data_date"] is None or item["hour_number"] is None):
            missing.append("local_time")
        if missing:
            found = {r: item["candidates"][r] for r in missing}
            raise Stop(f"{name}: unresolved required roles, candidates {found}")


def role_summary(roles):
    summary = {}
    keys = list(EXACT_ROLES) + ["forecast"] + [f"{f}.{r}" for f in FAMILIES for r in FAMILY_ROLES]
    for key in keys:
        names = {}
        unresolved = {}
        for file, item in roles.items():
            if "." in key:
                family, role = key.split(".")
                value = item["families"][family][role]
            else:
                value = item[key]
            if value is None:
                unresolved[file] = item["candidates"][key]
            else:
                names.setdefault(value, []).append(file)
        summary[key] = {
            "names": list(names),
            "resolved_files": sum(len(v) for v in names.values()),
            "unresolved_files": len(unresolved),
            "candidates": sorted({c for found in unresolved.values() for c in found}),
        }
    return summary


def fuel_evidence(headers):
    return [c for c in union_columns(headers) if any(word in c.lower() for word in FUEL_WORDS)]


def parse_times(series):
    values = series.fillna("").astype(str).str.strip()
    codes, uniques = pd.factorize(values)
    parsed = pd.to_datetime(pd.Series(uniques, dtype=object), format="mixed", errors="coerce")
    return pd.Series(parsed.to_numpy()[codes], index=series.index)


def local_dates(frame, roles):
    result = pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns]")
    if roles["data_date"] is not None:
        result = parse_times(frame[roles["data_date"]]).dt.normalize()
    if roles["local_time"] is not None:
        start = (parse_times(frame[roles["local_time"]]) - pd.Timedelta(hours=1)).dt.normalize()
        result = result.fillna(start)
    return result


def _chunks(name, columns):
    return pd.read_csv(
        raw_path(name),
        usecols=columns,
        dtype=str,
        keep_default_na=False,
        index_col=False,
        chunksize=CHUNK_ROWS,
    )


def date_guard(name, roles):
    columns = [roles[r] for r in ("data_date", "local_time") if roles[r] is not None]
    largest = None
    with _chunks(name, columns) as reader:
        for chunk in reader:
            dates = []
            unreadable = pd.Series(False, index=chunk.index)
            for role in ("data_date", "local_time"):
                column = roles[role]
                if column is None:
                    continue
                parsed = parse_times(chunk[column])
                unreadable |= parsed.isna() & (chunk[column].str.strip() != "")
                if role == "local_time":
                    parsed = parsed - pd.Timedelta(hours=1)
                dates.append(parsed.dt.normalize())
            latest = dates[0]
            for other in dates[1:]:
                latest = latest.where((latest >= other) | other.isna(), other)
            if unreadable.any() or latest.isna().any():
                raise Stop(f"{name}: a row has no readable local date")
            top = latest.max()
            largest = top if largest is None or top > largest else largest
    if largest is not None and largest > LAST_ALLOWED_DATE:
        raise Stop(f"{name}: local date {largest.date()} is after {LAST_ALLOWED_DATE.date()}")
    return largest


def distinct_codes(name, roles):
    found = set()
    with _chunks(name, [roles["ba_code"]]) as reader:
        for chunk in reader:
            found.update(chunk[roles["ba_code"]].unique())
    return found


def extract_ciso(headers, roles, path=None):
    path = path or config.EIA930_CISO_PATH
    union = union_columns(headers)
    parts = []
    counts = {}
    for name, columns in headers.items():
        kept = []
        with _chunks(name, columns) as reader:
            for chunk in reader:
                kept.append(chunk[chunk[roles[name]["ba_code"]] == CISO_CODE])
        part = pd.concat(kept, ignore_index=True) if kept else pd.DataFrame(columns=columns)
        counts[name] = len(part)
        parts.append(part.reindex(columns=union, fill_value=""))
    subset = pd.concat(parts, ignore_index=True)
    atomic.write_csv(subset, path, index=False)
    return counts


def read_subset(counts, path=None):
    path = path or config.EIA930_CISO_PATH
    subset = pd.read_csv(path, dtype=str, keep_default_na=False, index_col=False)
    if len(subset) != sum(counts.values()):
        raise Stop("subset row count does not match the extraction counts")
    segments = {}
    start = 0
    for name, count in counts.items():
        segments[name] = subset.iloc[start : start + count].reset_index(drop=True)
        start += count
    return segments


def to_number(series):
    cleaned = series.astype(str).str.replace(",", "", regex=False).str.replace(" ", "", regex=False)
    return pd.to_numeric(cleaned, errors="coerce").astype(float)


def non_blank(series):
    return series.astype(str).str.strip() != ""


def _stamp(value):
    return "" if pd.isna(value) else value.strftime("%Y-%m-%d %H:%M")


def _share(mask):
    return round(float(mask.mean()), 6) if len(mask) else float("nan")


def _hours_row(label, utc):
    valid = utc.dropna()
    row = {
        "file": label,
        "rows": len(utc),
        "unparseable_utc": int(utc.isna().sum()),
        "duplicated_utc": int(valid.duplicated().sum()),
    }
    if valid.empty:
        row.update(first_utc="", last_utc="", hours_expected=0, missing_hours=0, missing_runs=0, longest_run_hours=0)
        return row
    expected = pd.date_range(valid.min(), valid.max(), freq="h")
    positions = np.flatnonzero(~expected.isin(valid))
    runs = np.split(positions, np.flatnonzero(np.diff(positions) != 1) + 1) if positions.size else []
    row.update(
        first_utc=_stamp(valid.min()),
        last_utc=_stamp(valid.max()),
        hours_expected=len(expected),
        missing_hours=int(positions.size),
        missing_runs=len(runs),
        longest_run_hours=max((len(r) for r in runs), default=0),
    )
    return row


def coverage_table(segments, utc):
    rows = [_hours_row(name, utc[name]) for name in segments]
    rows.append(_hours_row(TOTAL, pd.concat(utc.values(), ignore_index=True)))
    return pd.DataFrame(rows, columns=TABLE_COLUMNS["eia930_coverage_by_halfyear.csv"])


def _is_value_column(column, roles):
    text_names = {item[r] for item in roles.values() for r in ("ba_code", "data_date", "local_time", "utc_time")}
    numeric_names = {item["hour_number"] for item in roles.values()}
    return column not in text_names and ("(mw)" in column.lower() or column in numeric_names)


def _first_utc(mask, utc):
    found = utc[mask].dropna()
    return found.min() if len(found) else pd.NaT


def column_tables(segments, headers, roles, utc):
    coverage = []
    flags = []
    forecasts = []
    for column in union_columns(headers):
        value_column = _is_value_column(column, roles)
        family = family_of(column)
        is_flag = family != "base" or any(w in column.lower() for w in FLAG_WORDS)
        is_forecast = "forecast" in column.lower()
        firsts = []
        filled_all = []
        bad_total = 0
        for name, frame in segments.items():
            present = column in headers[name]
            filled = non_blank(frame[column])
            bad = int((filled & to_number(frame[column]).isna()).sum()) if value_column else None
            bad_total += bad or 0
            first = _first_utc(filled, utc[name])
            firsts.append(first)
            filled_all.append(filled)
            coverage.append(
                {
                    "column": column,
                    "file": name,
                    "present": int(present),
                    "rows": len(frame),
                    "non_blank_share": _share(filled),
                    "unparseable_cells": bad,
                    "first_utc_nonblank": _stamp(first),
                }
            )
            if is_flag:
                flags.append(
                    {
                        "column": column,
                        "family": family,
                        "file": name,
                        "present": int(present),
                        "non_blank_share": _share(filled),
                    }
                )
            if is_forecast:
                forecasts.append(
                    {
                        "column": column,
                        "file": name,
                        "non_blank_share": _share(filled),
                        "first_utc_nonblank": _stamp(first),
                    }
                )
        filled = pd.concat(filled_all, ignore_index=True)
        first = min((f for f in firsts if not pd.isna(f)), default=pd.NaT)
        coverage.append(
            {
                "column": column,
                "file": TOTAL,
                "present": int(any(column in h for h in headers.values())),
                "rows": len(filled),
                "non_blank_share": _share(filled),
                "unparseable_cells": bad_total if value_column else None,
                "first_utc_nonblank": _stamp(first),
            }
        )
        if is_forecast:
            forecasts.append(
                {
                    "column": column,
                    "file": TOTAL,
                    "non_blank_share": _share(filled),
                    "first_utc_nonblank": _stamp(first),
                }
            )
    coverage = pd.DataFrame(coverage, columns=TABLE_COLUMNS["eia930_column_coverage.csv"])
    coverage["unparseable_cells"] = coverage["unparseable_cells"].astype("Int64")
    return (
        coverage,
        pd.DataFrame(flags, columns=TABLE_COLUMNS["eia930_flag_columns.csv"]),
        pd.DataFrame(forecasts, columns=TABLE_COLUMNS["eia930_forecast.csv"]),
    )


def _family_frame(frame, item):
    values = pd.DataFrame(index=frame.index)
    for role in FAMILY_ROLES:
        values[role] = to_number(frame[item[role]])
    active = [c for c in item["sources"] if non_blank(frame[c]).any()]
    sources = pd.DataFrame({c: to_number(frame[c]) for c in active}, index=frame.index)
    return values, sources


def closure_errors(values, sources):
    demand = values["demand"]
    generation = values["net_generation"]
    interchange = values["interchange"]
    errors = {
        "demand_minus": (demand - (generation - interchange)).abs(),
        "demand_plus": (demand - (generation + interchange)).abs(),
    }
    if sources.shape[1]:
        errors["generation"] = (generation - sources.sum(axis=1, min_count=sources.shape[1])).abs()
    else:
        errors["generation"] = pd.Series(np.nan, index=values.index)
    return pd.DataFrame(errors, index=values.index)


def _closure_row(family, identity, name, errors, demand, n_sources):
    used = errors.dropna()
    relative = (used / demand.reindex(used.index).where(lambda d: d != 0).abs() * 100).dropna()
    empty = used.empty
    return {
        "family": family,
        "identity": identity,
        "file": name,
        "rows_used": len(used),
        "n_source_columns": n_sources if identity == "generation" else None,
        "median_abs_error_mw": np.nan if empty else round(float(used.median()), 3),
        "p95_abs_error_mw": np.nan if empty else round(float(used.quantile(0.95)), 3),
        "p99_abs_error_mw": np.nan if empty else round(float(used.quantile(0.99)), 3),
        "max_abs_error_mw": np.nan if empty else round(float(used.max()), 3),
        "median_abs_error_pct_demand": np.nan if relative.empty else round(float(relative.median()), 4),
    }


def closure(segments, roles):
    rows = []
    unresolved = {}
    frames = {}
    signs = {}
    for family in FAMILIES:
        parts = []
        for name, frame in segments.items():
            item = roles[name]["families"][family]
            problem = family_problem(item)
            if problem:
                unresolved.setdefault(family, {})[name] = f"missing or ambiguous: {problem}"
                continue
            values, sources = _family_frame(frame, item)
            errors = closure_errors(values, sources)
            for identity in errors.columns:
                rows.append(_closure_row(family, identity, name, errors[identity], values["demand"], sources.shape[1]))
            parts.append((name, errors))
        if parts:
            frames[family] = [name for name, _ in parts]
            combined = pd.concat([e for _, e in parts], ignore_index=True)
            medians = {k: float(combined[k].median()) for k in ("demand_minus", "demand_plus")}
            if not all(np.isnan(v) for v in medians.values()):
                best = min(medians, key=lambda k: np.inf if np.isnan(medians[k]) else medians[k])
                signs[family] = {"smaller_median_identity": best, "median_abs_error_mw": medians}
    table = pd.DataFrame(rows, columns=TABLE_COLUMNS["eia930_closure_by_halfyear.csv"])
    table["n_source_columns"] = table["n_source_columns"].astype("Int64")
    return table, unresolved, frames, signs


def dst_rowcounts(segments, roles):
    if any(r["data_date"] is None or r["hour_number"] is None for r in roles.values()):
        return None
    dates = pd.concat(
        [parse_times(frame[roles[name]["data_date"]]).dt.normalize() for name, frame in segments.items()],
        ignore_index=True,
    )
    counts = dates.dropna().value_counts().sort_index()
    rows = [
        {"record": "histogram", "data_date": "", "rows_per_date": int(k), "n_dates": int(v)}
        for k, v in counts.value_counts().sort_index().items()
    ]
    rows += [
        {"record": "date_not_24", "data_date": d.strftime("%Y-%m-%d"), "rows_per_date": int(n), "n_dates": 1}
        for d, n in counts[counts != 24].items()
    ]
    return pd.DataFrame(rows, columns=TABLE_COLUMNS["eia930_dst_rowcounts.csv"])


def monthly_change_rank(monthly):
    if monthly.empty:
        return None, None, 0
    full = monthly.reindex(pd.period_range(monthly.index.min(), monthly.index.max(), freq="M"))
    changes = full.diff().dropna()
    if BREAK_AFTER not in changes.index or BREAK_BEFORE not in full.index:
        return None, None, len(changes)
    change = float(changes[BREAK_AFTER])
    rank = int((changes.abs() > abs(change)).sum()) + 1
    return change, rank, len(changes)


def monthly_share(numerator, denominator, month):
    both = numerator.notna() & denominator.notna()
    top = numerator[both].groupby(month[both]).sum()
    bottom = denominator[both].groupby(month[both]).sum()
    return (top / bottom.where(bottom != 0) * 100).dropna()


def break_screen(segments, roles, family, signs):
    names = list(segments)
    parts = []
    used = {"gas_share": {}, "other_share": {}}
    ambiguous = set()
    for name in names:
        frame = segments[name]
        item = roles[name]["families"][family]
        values, sources = _family_frame(frame, item)
        errors = closure_errors(values, sources)
        gas = [c for c in item["sources"] if "natural gas" in c.lower()]
        other = [c for c in item["sources"] if re.search(r"\b(other|unknown)\b", c, re.IGNORECASE)]
        part = pd.DataFrame(index=frame.index)
        part["month"] = local_dates(frame, roles[name]).dt.to_period("M")
        part["net_generation"] = values["net_generation"]
        if len(gas) != 1:
            ambiguous.add("gas_share")
            part["gas"] = np.nan
        else:
            part["gas"] = to_number(frame[gas[0]])
            used["gas_share"].setdefault(gas[0], None)
        if not other:
            ambiguous.add("other_share")
            part["other"] = np.nan
        else:
            part["other"] = pd.DataFrame({c: to_number(frame[c]) for c in other}).sum(axis=1, min_count=1)
            used["other_share"].update(dict.fromkeys(other))
        part["closure_demand"] = errors[signs[family]["smaller_median_identity"]]
        part["closure_generation"] = errors["generation"]
        parts.append(part)
    data = pd.concat(parts, ignore_index=True).dropna(subset=["month"])
    month = data["month"]
    demand_identity = signs[family]["smaller_median_identity"]
    series = {
        "gas_share": ("percentage points", monthly_share(data["gas"], data["net_generation"], month)),
        "other_share": ("percentage points", monthly_share(data["other"], data["net_generation"], month)),
        f"closure_{demand_identity}": ("MW", data.groupby(month)["closure_demand"].median().dropna()),
        "closure_generation": ("MW", data.groupby(month)["closure_generation"].median().dropna()),
    }
    rows = []
    for label, (unit, monthly) in series.items():
        change, rank, count = monthly_change_rank(monthly)
        status = "ok"
        if label in ambiguous:
            change, rank, count, status = None, None, 0, "unresolved: columns ambiguous or missing"
        elif change is None:
            status = "unresolved: November or December 2023 not available"
        rows.append(
            {
                "series": label,
                "family": family,
                "unit": unit,
                "columns_used": "|".join(used.get(label, {})),
                "change_nov_to_dec_2023": None if change is None else round(change, 4),
                "rank_abs": rank,
                "n_changes": count,
                "status": status,
            }
        )
    screen = pd.DataFrame(rows, columns=TABLE_COLUMNS["eia930_break_screen.csv"])
    screen["rank_abs"] = screen["rank_abs"].astype("Int64")
    window_rows = []
    for identity, column in ((demand_identity, "closure_demand"), ("generation", "closure_generation")):
        inside = data[(data["month"] >= WINDOW_START) & (data["month"] <= WINDOW_END)]
        grouped = inside.groupby("month")[column]
        for period, median, count in zip(grouped.median().index, grouped.median(), grouped.count()):
            window_rows.append(
                {
                    "family": family,
                    "identity": identity,
                    "month": str(period),
                    "hours": int(count),
                    "median_abs_error_mw": None if pd.isna(median) else round(float(median), 3),
                }
            )
    window = pd.DataFrame(window_rows, columns=TABLE_COLUMNS["eia930_closure_window.csv"])
    return screen, window


def audit(segments, headers, roles):
    utc = {name: parse_times(frame[roles[name]["utc_time"]]) for name, frame in segments.items()}
    tables = {"eia930_coverage_by_halfyear.csv": coverage_table(segments, utc)}
    coverage, flags, forecasts = column_tables(segments, headers, roles, utc)
    tables["eia930_column_coverage.csv"] = coverage
    tables["eia930_flag_columns.csv"] = flags
    tables["eia930_forecast.csv"] = forecasts
    closure_table, unresolved, frames, signs = closure(segments, roles)
    tables["eia930_closure_by_halfyear.csv"] = closure_table
    info = {"closure_unresolved": unresolved, "closure_sign": signs}
    dst = dst_rowcounts(segments, roles)
    if dst is None:
        info["dst"] = "unresolved: data_date or hour_number not resolved"
    else:
        tables["eia930_dst_rowcounts.csv"] = dst
    resolved = [f for f in FAMILIES if f in signs]
    if resolved:
        family = resolved[0]
        record = {name: segments[name] for name in frames[family]}
        screen, window = break_screen(record, roles, family, signs)
        tables["eia930_break_screen.csv"] = screen
        tables["eia930_closure_window.csv"] = window
        info["break_screen_family"] = family
        info["break_screen_files"] = list(record)
    else:
        info["break_screen"] = "unresolved: no family is resolvable"
    for table, frame in tables.items():
        write_table(table, frame)
    return tables, info


def run(user_agent, phase="explore", session=None, sleep=time.sleep):
    phase_gate(phase)
    previous = read_json(config.EIA930_LOG)
    log = {
        "phase": phase,
        "started_at": _now_utc(),
        "status": "running",
        "stop_reason": None,
        "steps": [],
        "user_agent": previous.get("user_agent"),
        "requests": list(previous.get("requests", [])),
        "requests_this_run": 0,
    }
    before = len(log["requests"])
    try:
        fetched = download(user_agent, session=session, sleep=sleep, log=log)
        log["steps"].append("download")
        log["downloaded"] = fetched["downloaded"]
        headers, schema_table, presence = schema()
        write_table("eia930_schema.csv", schema_table)
        write_table("eia930_schema_by_file.csv", presence)
        roles = resolve_roles(headers)
        log["identical_headers"] = schema_table["header_sha256"].nunique() == 1
        log["roles"] = role_summary(roles)
        log["fuel_evidence_columns"] = fuel_evidence(headers)
        log["steps"].append("schema")
        check_required_roles(roles)
        largest = max(date_guard(name, roles[name]) for name in ALLOWLIST)
        log["largest_local_date"] = str(largest.date())
        log["steps"].append("date guard")
        codes = sorted(set().union(*(distinct_codes(name, roles[name]) for name in ALLOWLIST)))
        log["ba_codes"] = codes
        if CISO_CODE not in codes:
            raise Stop(f"no balancing authority code equals {CISO_CODE}: {codes}")
        counts = extract_ciso(headers, roles)
        log["ciso_rows_per_file"] = counts
        log["steps"].append("subset")
        tables, info = audit(read_subset(counts), headers, roles)
        log.update(info)
        log["steps"].append("audit")
        log["status"] = "complete"
    except (Stop, HoldoutViolation) as exc:
        log["status"] = "stopped"
        log["stop_reason"] = str(exc)
        raise
    except Exception as exc:
        log["status"] = "error"
        log["stop_reason"] = type(exc).__name__
        raise
    finally:
        log["requests_this_run"] = len(log["requests"]) - before
        write_json(log, config.EIA930_LOG)
    return log, tables, fetched["robots"]
