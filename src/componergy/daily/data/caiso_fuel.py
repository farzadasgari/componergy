import datetime
import hashlib
import json
import os
import re
import time
from urllib.parse import urljoin, urlsplit

import numpy as np
import pandas as pd
import requests

from componergy.daily import config
from componergy.daily.data import atomic, eia930, fetch, robots

HOSTS = ("www.caiso.com", "content.caiso.com")
LAST_ALLOWED_DATE = datetime.date(2025, 12, 31)
PROBE_DATE = datetime.date(2020, 7, 15)
USER_AGENT_ENV = eia930.USER_AGENT_ENV
MAX_REDIRECTS = 3
REDIRECTS = (301, 302, 303, 307, 308)
SOURCE = "todays_outlook"
EXTRA_SPANS = (
    (datetime.date(2019, 7, 1), datetime.date(2020, 12, 31)),
    (datetime.date(2023, 10, 1), datetime.date(2024, 5, 31)),
)
HYBRID_UNTIL = datetime.date(2023, 2, 1)
GAS_NOTICE = "2023-12-13: CAISO natural gas tracking methodology changed; earlier data not comparable (R does not use gas)"
SHIFTS = (-2, -1, 0, 1, 2)
MIN_CORRELATION = 0.9
SHIFT_WINDOWS = {
    "2019-07-01..2019-09-30": ("2019-07-01", "2019-09-30"),
    "2020-08-25..2020-12-31": ("2020-08-25", "2020-12-31"),
}
SHIFT_SPLITS = {
    "diagnostic 2020-08-25..2020-10-31 (PDT)": ("2020-08-25", "2020-10-31"),
    "diagnostic 2020-11-02..2020-12-31 (PST)": ("2020-11-02", "2020-12-31"),
}
GAP_FIRST = pd.Timestamp("2019-10-01 22:00")
GAP_LAST = pd.Timestamp("2020-08-24 18:00")
OFFSET_HALFYEARS = ("2019H2", "2020H2")
HYDRO_PARTS = ("large_hydro", "small_hydro")
R_SUPPLY = ("solar", "wind", "geothermal", "biomass", "biogas", "small_hydro", "large_hydro", "nuclear", "other")
R_REST = ("natural_gas", "coal", "imports", "batteries")
EIA_GROUPS = {
    "fuel": ("net_generation", "gas", "hydro", "solar", "wind", "nuclear", "other"),
    "demand": ("demand",),
    "interchange": ("interchange",),
}
MIN_RUN = 7
MIN_DAY_HOURS = 20
SCREEN_MONTHS = (pd.Period("2023-06", freq="M"), pd.Period("2024-09", freq="M"))
CLOSURE_FIRST = datetime.date(2018, 7, 1)
BATTERY_YEARS = tuple(range(2020, 2026))

PHASE_D_WINDOW = (datetime.date(2023, 10, 1), datetime.date(2024, 5, 31))
PHASE_D_SPLIT = datetime.date(2023, 12, 13)
DEMAND_RESPONSE_FIRST = datetime.date(2022, 6, 4)
AGREEMENT_LIMIT_MW = 200
OFFSET_YEARS = tuple(range(2020, 2024))
D_TERMS = ("demand", "solar", "wind", "natural_gas", "hydro", "nuclear", "net_imports")
D_RULE_TERMS = ("demand", "solar", "wind", "hydro", "nuclear")

NG = "Net Generation (MW) from "
EIA_COLUMNS = {
    "demand": ["Demand (MW) (Adjusted)"],
    "net_generation": ["Net Generation (MW) (Adjusted)"],
    "interchange": ["Total Interchange (MW) (Adjusted)"],
    "gas": [NG + "Natural Gas (Adjusted)"],
    "nuclear": [NG + "Nuclear (Adjusted)"],
    "hydro": [
        NG + "Hydropower and Pumped Storage (Adjusted)",
        NG + "Hydropower Excluding Pumped Storage (Adjusted)",
    ],
    "solar": [NG + "Solar (Adjusted)"],
    "solar_without": [NG + "Solar without Integrated Battery Storage (Adjusted)"],
    "solar_with": [NG + "Solar witho Integrated Battery Storage (Adjusted)"],
    "wind": [NG + "Wind (Adjusted)"],
    "wind_without": [NG + "Wind without Integrated Battery Storage (Adjusted)"],
    "wind_with": [NG + "Wind with Integrated Battery Storage (Adjusted)"],
    "other_fuel": [NG + "Other Fuel Sources (Adjusted)"],
    "geothermal": [NG + "Geothermal (Adjusted)"],
}
OUTLOOK_HISTORY_URL = "https://www.caiso.com/outlook/history/{ymd}/fuelsource.csv"
KINDS = {"fuelsource": "missing", "demand": "missing_demand"}
DEMAND_URL = "https://www.caiso.com/outlook/history/{ymd}/demand.csv"
DEMAND_COLUMN = "current_demand"
DEMAND_EVIDENCE = [
    "https://www.caiso.com/todays-outlook/demand loads https://www.caiso.com/theme/js/outlook/outlook.js",
    "outlook.js: the demand chart for a past date reads /outlook/history/YYYYMMDD/demand.csv",
]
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


class Missing(Stop):
    def __init__(self, message, status):
        super().__init__(message)
        self.status = status


class Transient(Stop):
    pass


def check_date(day):
    if day > LAST_ALLOWED_DATE and not eia930.is_released(day):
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
    def __init__(self, user_agent, session=None, sleep=time.sleep, clock=time.monotonic, log_path=None):
        self.log_path = log_path or config.CAISO_PROBE_LOG
        self.client = eia930.Client(user_agent, session=session, sleep=sleep, clock=clock)
        self.hosts = eia930.read_json(config.CAISO_ROBOTS_LOG)

    def _save(self):
        eia930.write_json(self.hosts, config.CAISO_ROBOTS_LOG)

    def _log_request(self):
        log = eia930.read_json(self.log_path)
        log.setdefault("requests", []).append(dict(self.client.requests[-1]))
        eia930.write_json(log, self.log_path)

    def _send(self, url):
        try:
            response = self.client.get(url)
        except requests.RequestException as exc:
            self._log_request()
            raise Transient(f"request failed for {url}: {type(exc).__name__}")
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
            try:
                body = eia930._body_of(response) if status == 200 else b""
            except requests.RequestException as exc:
                response.close()
                raise Transient(f"reading failed for {url}: {type(exc).__name__}")
            headers = dict(response.headers)
            response.close()
            return {"url": url, "status": status, "headers": headers, "body": body}
        raise Stop(f"too many redirects: {url}")


def history_url(day, kind="fuelsource"):
    template = {"fuelsource": OUTLOOK_HISTORY_URL, "demand": DEMAND_URL}[kind]
    return template.format(ymd=check_date(day).strftime("%Y%m%d"))


def raw_path(day, kind="fuelsource"):
    if kind not in KINDS:
        raise Stop(f"unknown file kind: {kind}")
    return config.CAISO_RAW_DIR / "todays_outlook" / f"{check_date(day):%Y%m%d}_{kind}.csv"


def is_cached(path):
    if not path.is_file():
        return False
    entry = eia930.manifest_entries().get(fetch._repo_relative(path))
    return entry is not None and entry.get("sha256") == fetch._sha256_of(path)


def fetch_day(gate, day, kind="fuelsource"):
    url = history_url(day, kind)
    path = raw_path(day, kind)
    response = gate.get(url)
    if response["status"] != 200:
        raise Missing(f"{url}: HTTP {response['status']}", response["status"])
    body = response["body"]
    headers = {key.lower(): value for key, value in response["headers"].items()}
    if "html" in headers.get("content-type", "").lower() or body.lstrip().startswith(b"<"):
        raise Missing(f"{url}: returned an HTML page, not a CSV file", response["status"])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    tmp_path.write_bytes(body)
    os.replace(tmp_path, path)
    fetch.record(
        {
            "name": f"caiso todays outlook {kind} {day.isoformat()}",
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


def jjas_days():
    return [d for d in date_list() if d.month in config.SEASON_MONTHS]


def date_list():
    days = set()
    for year in range(2018, 2026):
        day = datetime.date(year, 6, 1)
        while day <= datetime.date(year, 9, 30):
            days.add(day)
            day += datetime.timedelta(days=1)
    for first, last in EXTRA_SPANS:
        day = first
        while day <= last:
            days.add(day)
            day += datetime.timedelta(days=1)
    return sorted(days)


def _record_missing(day, status, reason, kind):
    log = eia930.read_json(config.CAISO_BULK_LOG)
    log.setdefault(KINDS[kind], {})[day.isoformat()] = {"status": status, "reason": reason}
    eia930.write_json(log, config.CAISO_BULK_LOG)


def _cached_days(days, kind="fuelsource"):
    entries = eia930.manifest_entries()
    cached = set()
    for day in days:
        path = raw_path(day, kind)
        entry = entries.get(fetch._repo_relative(path))
        if entry is not None and path.is_file() and entry.get("sha256") == fetch._sha256_of(path):
            cached.add(day)
    return cached


def _fetch_with_retries(gate, day, sleep, kind):
    for attempt in range(eia930.RETRIES + 1):
        if attempt:
            sleep(eia930.BACKOFF ** attempt)
        try:
            fetch_day(gate, day, kind)
            return
        except Missing as exc:
            if exc.status in (401, 403):
                raise Stop(f"the server refused the request: {exc}")
            if exc.status != 429 and exc.status < 500:
                raise
            error = exc
        except Transient as exc:
            error = exc
    raise Stop(f"{day.isoformat()}: failed after {eia930.RETRIES + 1} attempts ({error})")


def download(days=None, environ=None, session=None, sleep=time.sleep, progress=None, kind="fuelsource"):
    days = date_list() if days is None else list(days)
    for day in days:
        check_date(day)
    missing = eia930.read_json(config.CAISO_BULK_LOG).get(KINDS[kind], {})
    cached = _cached_days(days, kind)
    pending = [day for day in days if day not in cached and day.isoformat() not in missing]
    if not pending:
        return 0
    gate = Gate(user_agent_from_env(environ), session=session, sleep=sleep, log_path=config.CAISO_BULK_LOG)
    for done, day in enumerate(pending, start=1):
        try:
            _fetch_with_retries(gate, day, sleep, kind)
        except Missing as exc:
            _record_missing(day, exc.status, str(exc), kind)
        if progress is not None and (done % 100 == 0 or done == len(pending)):
            progress(f"{kind}: {done}/{len(pending)} requested days, last {day.isoformat()}")
    return len(gate.client.requests)


def snake(name):
    return re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")


def utc_hours_of(day):
    edges = pd.DatetimeIndex([pd.Timestamp(day), pd.Timestamp(day + datetime.timedelta(days=1))])
    first, last = edges.tz_localize(config.LOCAL_TZ).tz_convert("UTC").tz_localize(None)
    return pd.date_range(first + pd.Timedelta(hours=1), last, freq="h")


def read_day(path):
    lines = [line for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    columns = [snake(name) for name in lines[0].split(",")][1:]
    cells = [line.split(",") for line in lines[1:]]
    if any(len(row) != len(columns) + 1 for row in cells):
        raise Stop(f"{path.name}: a row does not match the header")
    text = pd.DataFrame([row[1:] for row in cells], columns=columns).apply(lambda s: s.str.strip())
    values = text.apply(pd.to_numeric, errors="coerce")
    if int(((text != "") & values.isna()).sum().sum()):
        raise Stop(f"{path.name}: a cell is neither blank nor a number")
    return [row[0].strip() for row in cells], values


def has_next_midnight(labels):
    return len(labels) > 1 and clock_minutes(labels[-1]) == 0 and clock_minutes(labels[-2]) == 1435


def hourly_day(day, labels, values):
    if has_next_midnight(labels):
        labels, values = labels[:-1], values.iloc[:-1]
    minutes = [clock_minutes(label) for label in labels]
    if len(set(minutes)) != len(minutes) or any(m % 5 or not 0 <= m < 1440 for m in minutes):
        raise Stop(f"{day.isoformat()}: time labels are not distinct 5-minute clock times")
    local = pd.DatetimeIndex([pd.Timestamp(day) + pd.Timedelta(minutes=m) for m in minutes])
    utc = local.tz_localize(config.LOCAL_TZ, ambiguous="NaT", nonexistent="NaT")
    filled = values.notna().any(axis=1).to_numpy()
    nonexistent = local.tz_localize(config.LOCAL_TZ, ambiguous=True, nonexistent="NaT").isna()
    if (nonexistent & filled).any():
        raise Stop(f"{day.isoformat()}: values under a clock time that does not exist; DST convention unclear")
    keep = utc.notna() & filled
    ending = utc[keep].tz_convert("UTC").tz_localize(None).floor("h") + pd.Timedelta(hours=1)
    frame = values[keep].set_axis(ending)
    grid = utc_hours_of(day)
    hourly = frame.groupby(level=0).mean().reindex(grid)
    hourly["n_5min"] = frame.groupby(level=0).size().reindex(grid, fill_value=0)
    return hourly


def build_hourly(days):
    parts = []
    info = []
    for day in days:
        labels, values = read_day(raw_path(day))
        parts.append(hourly_day(day, labels, values))
        info.append(
            {
                "date": day.isoformat(),
                "rows": len(labels),
                "blank_rows": int(values.isna().all(axis=1).sum()),
                "next_midnight_row": has_next_midnight(labels),
                "columns": "|".join(values.columns),
                "sha256": fetch._sha256_of(raw_path(day)),
            }
        )
    table = pd.concat(parts)
    if table.index.duplicated().any():
        raise Stop("duplicated UTC hour in the CAISO table")
    return table.sort_index(), pd.DataFrame(info)


def local_start(utc_end):
    start = (utc_end - pd.Timedelta(hours=1)).tz_localize("UTC").tz_convert(config.LOCAL_TZ)
    return start.tz_localize(None)


def eia_table(path=None):
    wanted = [name for names in EIA_COLUMNS.values() for name in names]
    keys = ["Data Date", "UTC Time at End of Hour"]
    raw = pd.read_csv(path or config.EIA930_CISO_PATH, usecols=keys + wanted, dtype=str, keep_default_na=False)
    out = pd.DataFrame(index=raw.index)
    for role, names in EIA_COLUMNS.items():
        series = eia930.to_number(raw[names[0]])
        for name in names[1:]:
            series = series.fillna(eia930.to_number(raw[name]))
        out[role] = series
    for fuel in ("solar", "wind"):
        split = out[[f"{fuel}_without", f"{fuel}_with"]].sum(axis=1, min_count=1)
        out[fuel] = out[fuel].fillna(split)
    out["other"] = out["other_fuel"] + out["geothermal"].fillna(0)
    out["date"] = eia930.parse_times(raw["Data Date"]).dt.normalize()
    out.index = pd.DatetimeIndex(eia930.parse_times(raw["UTC Time at End of Hour"]))
    if out.index.isna().any() or out.index.duplicated().any():
        raise Stop("EIA-930 rows have unreadable or duplicated UTC times")
    return out.sort_index()


def halfyear(dates):
    dates = pd.DatetimeIndex(dates)
    return pd.Index([f"{d.year}H{1 if d.month <= 6 else 2}" for d in dates])


def shift_series(series, hours):
    return series.set_axis(series.index + pd.Timedelta(hours=hours))


def shift_correlations(reference, other, shifts=SHIFTS):
    shifted = pd.DataFrame({k: shift_series(other, k).reindex(reference.index) for k in shifts})
    mask = reference.notna() & shifted.notna().all(axis=1)
    return {k: float(reference[mask].corr(shifted.loc[mask, k])) for k in shifts}, int(mask.sum())


def best_shift(correlations):
    top = max(correlations.values())
    winners = [k for k, value in correlations.items() if value == top]
    return winners[0] if len(winners) == 1 else None


def shift_test(eia, caiso_hydro):
    rows = []
    spans = {**SHIFT_WINDOWS, "pooled": None, **SHIFT_SPLITS}
    for name, span in spans.items():
        if span is None:
            inside = np.zeros(len(eia), dtype=bool)
            for first, last in SHIFT_WINDOWS.values():
                inside |= (eia["date"] >= first).to_numpy() & (eia["date"] <= last).to_numpy()
        else:
            inside = (eia["date"] >= span[0]) & (eia["date"] <= span[1])
        correlations, hours = shift_correlations(eia.loc[inside, "hydro"], caiso_hydro)
        best = best_shift(correlations)
        row = {"window": name, "hours": hours, "best_shift": best}
        row.update({f"r_shift_{k:+d}": round(v, 5) for k, v in correlations.items()})
        rows.append(row)
    return pd.DataFrame(rows)


def chosen_shift(table):
    decisive = table[table["window"].isin([*SHIFT_WINDOWS, "pooled"])]
    bests = decisive["best_shift"]
    if bests.isna().any() or bests.nunique() != 1:
        raise Stop("the best hydro shift is not unique")
    shift = int(bests.iloc[0])
    if (decisive[f"r_shift_{shift:+d}"] < MIN_CORRELATION).any():
        raise Stop(f"hydro correlation below {MIN_CORRELATION} at the best shift {shift:+d}")
    return shift


def parts_sum(table, parts):
    return table.reindex(columns=list(parts)).sum(axis=1, min_count=len(parts))


def agreement(reference, other, labels, difference_name):
    frame = pd.DataFrame({"a": reference, "b": other.reindex(reference.index), "half": labels}).dropna()
    rows = []
    for half, group in frame.groupby("half"):
        difference = group["a"] - group["b"]
        rows.append(
            {
                "halfyear": half,
                "hours": len(group),
                "correlation": round(float(group["a"].corr(group["b"])), 4),
                difference_name: round(float(difference.median()), 1),
                "median_abs_difference_mw": round(float(difference.abs().median()), 1),
            }
        )
    return pd.DataFrame(rows)


def adjacent_offset(agreement_table, column):
    found = agreement_table.set_index("halfyear")[column]
    if any(half not in found.index for half in OFFSET_HALFYEARS):
        raise Stop(f"no overlap in one of the half-years {OFFSET_HALFYEARS}")
    return float(np.mean([found[half] for half in OFFSET_HALFYEARS]))


def gap_hours(periods=None):
    stamps = pd.Series(0.0, index=pd.date_range(GAP_FIRST, GAP_LAST, freq="h"))
    if periods is None:
        return stamps.index
    return restamp(stamps, local_start(stamps.index).normalize(), periods).index


def gap_fill(caiso_part, offset, name, rule, hours):
    filled = (caiso_part.reindex(hours) + offset).dropna().round(3)
    return pd.DataFrame({"utc_time": filled.index, name: filled.to_numpy(), "rule": rule})


def with_fill(series, fill, hours):
    out = series.copy()
    gap = out.index[out.index.isin(hours)]
    out.loc[gap] = out.loc[gap].fillna(fill.reindex(gap))
    return out


def jjas_grid():
    days = [d for d in date_list() if d.month in config.SEASON_MONTHS and d >= CLOSURE_FIRST]
    return pd.DatetimeIndex(np.concatenate([utc_hours_of(d).to_numpy() for d in days]))


def battery_profiles(eia, caiso):
    start = local_start(eia.index)
    frame = pd.DataFrame(
        {
            "battery": caiso["batteries"].reindex(eia.index).to_numpy(),
            "error": (eia["demand"] - eia["net_generation"] + eia["interchange"]).to_numpy(),
            "year": start.year,
            "hour": start.hour,
            "month": start.month,
            "after": start >= pd.Timestamp(HYBRID_UNTIL),
        }
    ).dropna()
    frame = frame[frame["month"].isin(config.SEASON_MONTHS) & frame["year"].isin(BATTERY_YEARS)]
    groups = {str(year): group for year, group in frame.groupby("year")}
    groups["from_2023_02_01"] = frame[frame["after"]]
    profile = pd.DataFrame(index=pd.Index(range(24), name="hour"))
    rows = []
    for name, group in groups.items():
        means = group.groupby("hour")[["battery", "error"]].mean().reindex(range(24))
        profile[f"battery_{name}"] = means["battery"].round(0)
        profile[f"error_{name}"] = means["error"].round(0)
        rows.append(
            {
                "period": name,
                "hours": len(group),
                "profile_correlation": round(float(means["battery"].corr(means["error"])), 4),
            }
        )
    return profile.reset_index(), pd.DataFrame(rows)


def closure_preview(eia, caiso, hydro_fill, hours):
    grid = jjas_grid()
    at = eia.reindex(grid)
    hydro = with_fill(at["hydro"], hydro_fill, hours)
    r_fill = at["demand"] - (hydro + at["solar"] + at["wind"] + at["nuclear"] + at["other"])
    base = at["gas"] - at["interchange"]
    batteries = caiso["batteries"].reindex(grid)
    start = local_start(grid)
    remainder = r_fill - (base + batteries)
    without = (r_fill - base).where(remainder.notna() & (start < pd.Timestamp(HYBRID_UNTIL)))
    frame = pd.DataFrame(
        {
            "defined": r_fill.notna().to_numpy(),
            "remainder": remainder.to_numpy(),
            "without": without.to_numpy(),
        }
    )
    rows = []
    for year, group in frame.groupby(start.year):
        rows.append(
            {
                "year": int(year),
                "jjas_hours": len(group),
                "r_fill_coverage": round(float(group["defined"].mean()), 4),
                "remainder_hours": int(group["remainder"].count()),
                "median_remainder_mw": round(float(group["remainder"].median()), 1),
                "median_remainder_without_batteries_before_2023_02_mw": round(float(group["without"].median()), 1),
            }
        )
    return pd.DataFrame(rows)


def demand_column(columns):
    if list(columns).count(DEMAND_COLUMN) != 1:
        raise Stop(f"no single {DEMAND_COLUMN} column among {list(columns)}")
    return DEMAND_COLUMN


def build_demand(days):
    parts = []
    headers = set()
    for day in days:
        labels, values = read_day(raw_path(day, "demand"))
        headers.add("|".join(values.columns))
        actual = values[[demand_column(values.columns)]].set_axis(["demand"], axis=1)
        parts.append(hourly_day(day, labels, actual))
    table = pd.concat(parts)
    if table.index.duplicated().any():
        raise Stop("duplicated UTC hour in the CAISO demand table")
    return table.sort_index(), sorted(headers)


def daily_shift(reference, other, date):
    shifted = pd.DataFrame({k: shift_series(other, k).reindex(reference.index) for k in SHIFTS})
    mask = reference.notna() & shifted.notna().all(axis=1)
    found = {}
    for day, group in reference[mask].groupby(date[mask]):
        if len(group) < MIN_DAY_HOURS or group.std() == 0:
            continue
        correlations = shifted.loc[group.index].corrwith(group).to_dict()
        best = best_shift(correlations)
        if best is not None and correlations[best] > MIN_CORRELATION:
            found[day] = best
    return pd.Series(found, dtype=int).sort_index()


def solar_time_shift(reference, other, date):
    wall = local_start(reference.index).hour + 0.5
    frame = pd.DataFrame(
        {"a": reference.clip(lower=0), "b": other.reindex(reference.index).clip(lower=0), "h": wall, "day": date}
    ).dropna()
    frame["ah"] = frame["a"] * frame["h"]
    frame["bh"] = frame["b"] * frame["h"]
    total = frame.groupby("day")[["a", "b", "ah", "bh"]].sum()
    total = total[(frame.groupby("day").size() >= MIN_DAY_HOURS) & (total["a"] > 0) & (total["b"] > 0)]
    return (total["ah"] / total["a"] - total["bh"] / total["b"]).round().astype(int)


def periods_of(daily):
    days, values = list(daily.index), [int(v) for v in daily]

    def sustained(i):
        window = values[i : i + MIN_RUN]
        return len(window) == MIN_RUN and len(set(window)) == 1

    start = next((i for i in range(len(values)) if sustained(i)), None)
    if start is None:
        raise Stop("no sustained shift; the time convention cannot be determined")
    periods = [{"first_day": days[0], "shift": values[start], "last_day_before": None}]
    last_agreeing = days[start]
    for i in range(start, len(values)):
        if values[i] == periods[-1]["shift"]:
            last_agreeing = days[i]
        elif sustained(i):
            periods.append({"first_day": days[i], "shift": values[i], "last_day_before": last_agreeing})
            last_agreeing = days[i]
    return periods


def shift_of(dates, periods):
    firsts = np.array([np.datetime64(p["first_day"], "ns") for p in periods])
    position = np.searchsorted(firsts, pd.DatetimeIndex(dates).to_numpy(), side="right") - 1
    return np.array([p["shift"] for p in periods])[np.clip(position, 0, None)]


def restamp(series, date, periods):
    hours = pd.to_timedelta(shift_of(date, periods), unit="h")
    out = series.set_axis(series.index - hours)
    return out[~out.index.duplicated(keep="last")].sort_index()


def period_table(name, daily, periods):
    rows = []
    for i, period in enumerate(periods):
        end = periods[i + 1]["first_day"] if i + 1 < len(periods) else None
        inside = daily[(daily.index >= period["first_day"]) & ((daily.index < end) if end is not None else True)]
        rows.append(
            {
                "series": name,
                "shift": period["shift"],
                "first_day": str(period["first_day"].date()),
                "last_day_of_previous": None if period["last_day_before"] is None else str(period["last_day_before"].date()),
                "last_day": str(inside.index.max().date()),
                "days_determined": len(inside),
                "days_disagreeing": int((inside != period["shift"]).sum()),
            }
        )
    return rows


def align_eia(eia, caiso, demand):
    references = {
        "fuel": (eia["solar"], caiso["solar"]),
        "demand": (eia["demand"], demand["demand"]),
        "interchange": (-eia["interchange"], caiso["imports"]),
    }
    periods, rows = {}, []
    for group, (reference, other) in references.items():
        daily = daily_shift(reference, other, eia["date"])
        periods[group] = periods_of(daily)
        rows += period_table(f"{group} (correlation)", daily, periods[group])
    solar = solar_time_shift(eia["solar"], caiso["solar"], eia["date"])
    rows += period_table("fuel (solar-weighted time)", solar, periods_of(solar))
    columns = {}
    dropped = {}
    for group, names in EIA_GROUPS.items():
        for name in names:
            columns[name] = restamp(eia[name], eia["date"], periods[group])
            dropped[name] = len(eia) - len(columns[name])
    aligned = pd.DataFrame(columns).sort_index()
    aligned["date"] = local_start(aligned.index).normalize()
    return aligned, periods, pd.DataFrame(rows), dropped


def residual_shifts(aligned, caiso, demand):
    generation = [c for c in caiso.columns if c not in ("imports", "batteries", "n_5min")]
    pairs = {
        "demand": (aligned["demand"], demand["demand"]),
        "net_generation": (aligned["net_generation"], parts_sum(caiso, generation)),
        "interchange": (-aligned["interchange"], caiso["imports"]),
        "gas": (aligned["gas"], caiso["natural_gas"]),
        "hydro": (aligned["hydro"], parts_sum(caiso, HYDRO_PARTS)),
        "solar": (aligned["solar"], caiso["solar"]),
        "wind": (aligned["wind"], caiso["wind"]),
        "nuclear": (aligned["nuclear"], caiso["nuclear"]),
    }
    halves = halfyear(aligned["date"])
    rows = []
    for half in sorted(set(halves)):
        row = {"halfyear": half}
        for name, (reference, other) in pairs.items():
            correlations, hours = shift_correlations(reference[halves == half], other)
            if hours < 100:
                row[name] = None
                continue
            best = max(correlations, key=correlations.get)
            row[name] = f"{best:+d} {correlations[best]:.3f}"
        rows.append(row)
    return pd.DataFrame(rows)


def caiso_r(caiso, demand):
    at = demand["demand"].reindex(caiso.index)
    r = at - parts_sum(caiso, R_SUPPLY)
    return pd.DataFrame({"r_caiso_mw": r, "closure_caiso_mw": r - parts_sum(caiso, R_REST)}, index=caiso.index)


def r_report(series):
    grid = pd.DatetimeIndex(np.concatenate([utc_hours_of(d).to_numpy() for d in jjas_days()]))
    at = series.reindex(grid)
    start = local_start(grid)
    rows = []
    for year, group in at.groupby(start.year):
        absolute = group["closure_caiso_mw"].abs()
        rows.append(
            {
                "year": int(year),
                "jjas_hours": len(group),
                "r_coverage": round(float(group["r_caiso_mw"].notna().mean()), 4),
                "closure_coverage": round(float(absolute.notna().mean()), 4),
                "median_abs_closure_mw": round(float(absolute.median()), 1),
                "p95_abs_closure_mw": round(float(absolute.quantile(0.95)), 1),
            }
        )
    closure = at["closure_caiso_mw"]
    by_hour = closure.groupby([start.hour, start.year]).median().unstack().round(0)
    by_hour.columns = [str(year) for year in by_hour.columns]
    return pd.DataFrame(rows), by_hour.rename_axis("hour").reset_index()


def gas_screen(caiso):
    supply = [c for c in caiso.columns if c != "n_5min"]
    month = local_start(caiso.index).to_period("M")
    inside = (month >= SCREEN_MONTHS[0]) & (month <= SCREEN_MONTHS[1])
    frame = caiso[inside]
    labels = pd.Series(month[inside], index=frame.index)
    share = eia930.monthly_share(frame["other"], parts_sum(frame, supply), labels)
    change, rank, count = eia930.monthly_change_rank(share)
    table = pd.DataFrame({"month": [str(m) for m in share.index], "other_share_pct": share.round(4).to_numpy()})
    result = {
        "months": len(share),
        "change_nov_to_dec_2023_pct_points": None if change is None else round(change, 4),
        "rank_abs": rank,
        "n_changes": count,
        "share_zero_every_month": bool((share == 0).all()),
    }
    if result["share_zero_every_month"]:
        result["rank_abs"] = None
    return table, result


def runs_of(index):
    if not len(index):
        return []
    breaks = np.flatnonzero(np.diff(index.to_numpy()) != np.timedelta64(1, "h")) + 1
    return [(part[0], part[-1]) for part in np.split(index.to_numpy(), breaks)]


def _table(frame, name):
    atomic.write_csv(frame, config.OUT_TABLES / name, index=False)
    return json.loads(frame.to_json(orient="records"))


def _hours_table(table, path):
    frame = table.copy()
    frame["utc_time"] = pd.DatetimeIndex(frame["utc_time"]).strftime("%Y-%m-%d %H:%M")
    atomic.write_csv(frame, path, index=False)


def check():
    requested = date_list()
    bulk = eia930.read_json(config.CAISO_BULK_LOG)
    present = {}
    for kind, key in KINDS.items():
        missing = bulk.get(key, {})
        cached = _cached_days(requested, kind)
        unaccounted = [d for d in requested if d not in cached and d.isoformat() not in missing]
        if unaccounted:
            raise Stop(f"{len(unaccounted)} requested {kind} dates are neither downloaded nor listed as missing")
        present[kind] = sorted(cached)
    days = present["fuelsource"]
    caiso, info = build_hourly(days)
    demand, demand_headers = build_demand(present["demand"])
    eia = eia_table()
    log = {"task": "S1g", "phase": "B+C", "status": "running", "notices": [GAS_NOTICE]}

    aligned, periods, period_rows, dropped = align_eia(eia, caiso, demand)
    log["alignment_periods"] = _table(period_rows, "caiso_alignment_periods.csv")
    log["alignment_hours_dropped_at_changes"] = dropped
    log["alignment_residual"] = _table(residual_shifts(aligned, caiso, demand), "caiso_alignment_residual.csv")
    shift_table = shift_test(aligned, parts_sum(caiso, HYDRO_PARTS))
    log["g3_shift"] = _table(shift_table, "caiso_shift.csv")
    eia930.write_json(log, config.CAISO_CHECKS_LOG)
    if chosen_shift(shift_table) != 0:
        raise Stop("after re-stamping, the best hydro shift is not zero")

    short = info[(info["rows"] != 288) | (info["blank_rows"] > 0)]
    variants = info.groupby("columns")["date"].agg(["min", "max", "count"]).reset_index()
    dst = []
    for day in [d for d in days if len(utc_hours_of(d)) != 24]:
        row = info.set_index("date").loc[day.isoformat()]
        hours = caiso.reindex(utc_hours_of(day))
        dst.append(
            {
                "date": day.isoformat(),
                "file_rows": int(row["rows"]),
                "blank_rows": int(row["blank_rows"]),
                "table_rows": len(utc_hours_of(day)),
                "hours_without_data": int((hours["n_5min"] == 0).sum()),
                "demand_hours_without_data": int((demand.reindex(utc_hours_of(day))["n_5min"] == 0).sum()),
            }
        )
    log["g2"] = {
        "requested_days": len(requested),
        "present": {kind: len(found) for kind, found in present.items()},
        "missing": {kind: bulk.get(key, {}) for kind, key in KINDS.items()},
        "duplicated_utc_hours": int(caiso.index.duplicated().sum() + demand.index.duplicated().sum()),
        "identical_files": int(info["sha256"].duplicated().sum()),
        "dates_with_trailing_midnight_row_dropped": info.loc[info["next_midnight_row"], "date"].tolist(),
        "hours": len(caiso),
        "hours_without_data": int((caiso["n_5min"] == 0).sum()),
        "hours_partial": int(((caiso["n_5min"] > 0) & (caiso["n_5min"] < 12)).sum()),
        "demand_hours_without_data": int((demand["n_5min"] == 0).sum()),
        "demand_hours_partial": int(((demand["n_5min"] > 0) & (demand["n_5min"] < 12)).sum()),
        "demand_hours_not_positive": int((demand["demand"] <= 0).sum()),
        "header_variants": json.loads(variants.to_json(orient="records")),
        "demand_header_variants": demand_headers,
        "days_not_288_full_rows": _table(short[["date", "rows", "blank_rows"]], "caiso_day_rows.csv"),
        "dst_days": _table(pd.DataFrame(dst), "caiso_dst_days.csv"),
    }

    local = (caiso.index.tz_localize("UTC").tz_convert(config.LOCAL_TZ)).tz_localize(None)
    hourly = caiso.drop(columns="n_5min").round(3)
    hourly.insert(0, "source", SOURCE)
    hourly.insert(0, "local_time", local.strftime("%Y-%m-%d %H:%M"))
    hourly.insert(0, "utc_time", caiso.index.strftime("%Y-%m-%d %H:%M"))
    hybrid = (local_start(caiso.index) < pd.Timestamp(HYBRID_UNTIL)).astype(int)
    hourly["battery_includes_hybrid"] = hybrid
    hourly["n_5min"] = caiso["n_5min"].astype(int)
    atomic.write_csv(hourly, config.CAISO_HOURLY_PATH, index=False)
    demand_local = demand.index.tz_localize("UTC").tz_convert(config.LOCAL_TZ).strftime("%Y-%m-%d %H:%M")
    atomic.write_csv(
        pd.DataFrame(
            {
                "utc_time": demand.index.strftime("%Y-%m-%d %H:%M"),
                "local_time": demand_local,
                "demand_mw": demand["demand"].round(3).to_numpy(),
                "n_5min": demand["n_5min"].astype(int).to_numpy(),
            }
        ),
        config.CAISO_DEMAND_PATH,
        index=False,
    )

    halves = halfyear(aligned["date"])
    hydro = parts_sum(caiso, HYDRO_PARTS)
    hydro_agreement = agreement(aligned["hydro"], hydro, halves, "median_eia_minus_caiso_mw")
    log["g4_hydro"] = _table(hydro_agreement, "caiso_hydro_agreement.csv")

    hours = gap_hours(periods["fuel"])
    offset = adjacent_offset(hydro_agreement, "median_eia_minus_caiso_mw")
    rule = f"caiso {' + '.join(HYDRO_PARTS)} + offset {offset:.2f} MW"
    fill = gap_fill(hydro, offset, "hydro_mw", rule, hours)
    _hours_table(fill, config.CAISO_HYDRO_FILL_PATH)
    outside = aligned.loc[(aligned.index < hours.min()) | (aligned.index > hours.max()), "hydro"]
    log["g5_fill"] = {
        "offset_mw": round(offset, 2),
        "mapping": list(HYDRO_PARTS),
        "gap_first_utc_caiso_clock": str(hours.min()),
        "gap_last_utc_caiso_clock": str(hours.max()),
        "gap_hours": len(hours),
        "filled_hours": len(fill),
        "eia_blank_inside_gap": int(aligned["hydro"].reindex(hours).isna().sum()),
        "eia_blank_outside_gap_from_2018_07": int(outside[outside.index >= "2018-07-02"].isna().sum()),
    }

    imports = caiso["imports"]
    net_imports = -aligned["interchange"]
    import_agreement = agreement(imports.reindex(aligned.index), net_imports, halves, "median_caiso_minus_eia_mw")
    log["g7_imports"] = _table(import_agreement, "caiso_imports.csv")
    window = aligned[(aligned["date"] >= "2024-07-01") & (aligned["date"] <= "2024-12-31")]
    blank = window.index[window["interchange"].isna()]
    covered = blank[imports.reindex(blank).notna().to_numpy()]
    listed = pd.DataFrame({"utc_time": covered.strftime("%Y-%m-%d %H:%M")})
    atomic.write_csv(listed, config.OUT_TABLES / "caiso_imports_blank_interchange_hours.csv", index=False)
    log["g7_blank_2024h2"] = {
        "eia_blank_hours": len(blank),
        "with_caiso_imports": len(covered),
        "runs": len(runs_of(covered)),
        "first_utc": str(covered.min()) if len(covered) else None,
        "last_utc": str(covered.max()) if len(covered) else None,
    }

    profile, correlation = battery_profiles(aligned, caiso)
    log["g8_profile"] = _table(profile, "caiso_battery_profile.csv")
    log["g8_correlation"] = _table(correlation, "caiso_battery_correlation.csv")
    filled = fill.set_index("utc_time")["hydro_mw"]
    log["g9_closure"] = _table(closure_preview(aligned, caiso, filled, hours), "caiso_closure.csv")

    series = caiso_r(caiso, demand)
    r_table = series.round(3)
    r_table.insert(0, "local_time", local.strftime("%Y-%m-%d %H:%M"))
    r_table.insert(0, "utc_time", series.index.strftime("%Y-%m-%d %H:%M"))
    r_table["battery_includes_hybrid"] = hybrid
    atomic.write_csv(r_table, config.CAISO_R_PATH, index=False)
    yearly, by_hour = r_report(series)
    log["c_closure"] = _table(yearly, "caiso_r_closure.csv")
    log["c_closure_by_hour"] = _table(by_hour, "caiso_r_closure_by_hour.csv")
    shares, screen = gas_screen(caiso)
    log["c_other_share"] = _table(shares, "caiso_other_share.csv")
    log["c_other_share_screen"] = screen

    urls = [
        r["url"]
        for path in (config.CAISO_PROBE_LOG, config.CAISO_BULK_LOG)
        for r in eia930.read_json(path).get("requests", [])
    ]
    log["g1"] = {
        "requests_probe": len(eia930.read_json(config.CAISO_PROBE_LOG).get("requests", [])),
        "requests_download": len(eia930.read_json(config.CAISO_BULK_LOG).get("requests", [])),
        "urls_with_2026": sum("/2026" in url for url in urls),
        "robots": {host: entry["status"] for host, entry in eia930.read_json(config.CAISO_ROBOTS_LOG).items()},
    }
    log["status"] = "complete"
    eia930.write_json(log, config.CAISO_CHECKS_LOG)
    return log


def clock_of(labels):
    if has_next_midnight(labels):
        labels = labels[:-1]
    return [clock_minutes(label) for label in labels]


def probe_demand(environ=None, session=None, sleep=time.sleep):
    made = download([PROBE_DATE], environ=environ, session=session, sleep=sleep, kind="demand")
    path = raw_path(PROBE_DATE, "demand")
    if not path.is_file():
        raise Stop("the demand route gave no file for the probe day")
    described = describe(path)
    fuel_labels = read_day(raw_path(PROBE_DATE))[0]
    labels = read_day(path)[0]
    report = {
        "task": "S1g",
        "phase": "C probe",
        "url": history_url(PROBE_DATE, "demand"),
        "evidence": DEMAND_EVIDENCE,
        "date": PROBE_DATE.isoformat(),
        **described,
        "rows_in_fuelsource": len(fuel_labels),
        "trailing_next_midnight_row": has_next_midnight(labels),
        "labels_match_fuelsource": clock_of(labels) == clock_of(fuel_labels),
    }
    eia930.write_json(report, config.CAISO_DEMAND_PROBE_LOG)
    return report, made


def present_days(kind):
    requested = date_list()
    missing = eia930.read_json(config.CAISO_BULK_LOG).get(KINDS[kind], {})
    cached = _cached_days(requested, kind)
    unaccounted = [d for d in requested if d not in cached and d.isoformat() not in missing]
    if unaccounted:
        raise Stop(f"{len(unaccounted)} requested {kind} dates are neither downloaded nor listed as missing")
    return sorted(cached)


def build_demand_response(days):
    parts = []
    for day in [d for d in days if d >= DEMAND_RESPONSE_FIRST]:
        labels, values = read_day(raw_path(day, "demand"))
        if "demand_response" not in values.columns:
            raise Stop(f"{day.isoformat()}: no demand_response column")
        total = values[demand_column(values.columns)] + values["demand_response"].fillna(0)
        frame = pd.DataFrame({"with_response": total, "response": values["demand_response"].fillna(0)})
        frame.loc[total.isna(), "response"] = np.nan
        parts.append(hourly_day(day, labels, frame))
    return pd.concat(parts).sort_index()


def term_differences(eia, caiso, demand):
    at = eia.reindex(caiso.index)
    pairs = {
        "demand": (demand["demand"].reindex(caiso.index), at["demand"]),
        "solar": (caiso["solar"], at["solar"]),
        "wind": (caiso["wind"], at["wind"]),
        "natural_gas": (caiso["natural_gas"], at["gas"]),
        "hydro": (parts_sum(caiso, HYDRO_PARTS), at["hydro"]),
        "nuclear": (caiso["nuclear"], at["nuclear"]),
        "net_imports": (caiso["imports"], -at["interchange"]),
    }
    return pd.DataFrame({term: pairs[term][0] - pairs[term][1] for term in D_TERMS}, index=caiso.index)


def differences_by_hour(differences):
    grid = pd.DatetimeIndex(np.concatenate([utc_hours_of(d).to_numpy() for d in jjas_days()]))
    at = differences.reindex(grid)
    start = local_start(grid)
    tables = {}
    for term in at.columns:
        table = at[term].groupby([start.hour, start.year]).median().unstack().round(0)
        table.columns = [str(year) for year in table.columns]
        tables[term] = table.rename_axis("hour").reset_index()
    return tables


def differences_split(differences):
    start = local_start(differences.index)
    first, last = (pd.Timestamp(day) for day in PHASE_D_WINDOW)
    split = pd.Timestamp(PHASE_D_SPLIT)
    periods = (
        (f"{PHASE_D_WINDOW[0]}..{PHASE_D_SPLIT - datetime.timedelta(days=1)}", (start >= first) & (start < split)),
        (f"{PHASE_D_SPLIT}..{PHASE_D_WINDOW[1]}", (start >= split) & (start < last + pd.Timedelta(days=1))),
    )
    rows = []
    for term in differences.columns:
        for name, inside in periods:
            values = differences.loc[inside, term]
            rows.append(
                {
                    "term": term,
                    "period": name,
                    "hours": int(values.count()),
                    "median_caiso_minus_eia_mw": round(float(values.median()), 1),
                }
            )
    return pd.DataFrame(rows)


def r_eia(eia, hydro_fill, hours):
    hydro = with_fill(eia["hydro"], hydro_fill, hours)
    return eia["demand"] - (hydro + eia["solar"] + eia["wind"] + eia["nuclear"] + eia["other"])


def r_comparison(caiso_series, eia_series):
    at = caiso_series.reindex(eia_series.index)
    start = local_start(eia_series.index)
    evening = (start.hour >= config.EVENING_START_HOUR) & (start.hour < config.EVENING_END_HOUR)
    labels = pd.Series(halfyear(start), index=eia_series.index)
    name = "median_caiso_minus_eia_mw"
    tables = []
    for hours, mask in (("all", np.ones(len(at), dtype=bool)), ("17-21", evening)):
        table = agreement(at[mask], eia_series[mask], labels[mask], name)
        table.insert(1, "window", hours)
        tables.append(table[["halfyear", "window", "hours", "correlation", name]])
    return pd.concat(tables).sort_values(["halfyear", "window"], ascending=[True, False]).reset_index(drop=True)


def demand_response_comparison(eia, demand, response):
    frame = pd.DataFrame(
        {
            "current": demand["demand"].reindex(response.index),
            "with_response": response["with_response"],
            "response": response["response"],
            "eia": eia["demand"].reindex(response.index),
        }
    ).dropna()
    return pd.DataFrame(
        [
            {
                "from": DEMAND_RESPONSE_FIRST.isoformat(),
                "hours": len(frame),
                "hours_with_nonzero_demand_response": int((frame["response"] != 0).sum()),
                "median_current_minus_eia_mw": round(float((frame["current"] - frame["eia"]).median()), 1),
                "median_current_plus_response_minus_eia_mw": round(
                    float((frame["with_response"] - frame["eia"]).median()), 1
                ),
            }
        ]
    )


def agreement_limit(tables):
    rows = []
    for term in D_RULE_TERMS:
        cells = tables[term].set_index("hour")
        over = cells.abs() > AGREEMENT_LIMIT_MW
        recent = [str(year) for year in OFFSET_YEARS if str(year) in cells.columns]
        rows.append(
            {
                "term": term,
                "cells": int(cells.count().sum()),
                "max_abs_median_mw": round(float(cells.abs().max().max()), 0),
                "cells_over_limit": int(over.sum().sum()),
                "cells_over_limit_2020_2023": int(over[recent].sum().sum()),
                "years_over_limit": " ".join(year for year in cells.columns if over[year].any()),
            }
        )
    return pd.DataFrame(rows)


def markdown_table(frame):
    def cell(value):
        if pd.isna(value):
            return "-"
        if isinstance(value, float) and value.is_integer():
            return str(int(value))
        return str(value)

    lines = ["| " + " | ".join(str(c) for c in frame.columns) + " |", "|" + "---|" * len(frame.columns)]
    for row in frame.itertuples(index=False):
        lines.append("| " + " | ".join(cell(v) for v in row) + " |")
    return "\n".join(lines)


def phase_d_sections(result):
    sections = [
        (f"D1 median CAISO minus EIA-930, JJAS, {term}, MW by Pacific hour", table)
        for term, table in result["by_hour"].items()
    ]
    sections.append(("D1 split at the gas notice, all hours", result["split"]))
    sections.append(("D2 R_caiso against R_EIA by half-year, difference is R_caiso minus R_EIA", result["r"]))
    sections.append(("D3 demand response, all hours", result["response"]))
    sections.append((f"Rule check: D1 cells with absolute median above {AGREEMENT_LIMIT_MW} MW", result["limit"]))
    return sections


def phase_d():
    caiso, _ = build_hourly(present_days("fuelsource"))
    demand_days = present_days("demand")
    demand, _ = build_demand(demand_days)
    aligned, periods, _, _ = align_eia(eia_table(), caiso, demand)
    fill = pd.read_csv(config.CAISO_HYDRO_FILL_PATH)
    filled = fill.set_index(pd.DatetimeIndex(fill["utc_time"]))["hydro_mw"]
    differences = term_differences(aligned, caiso, demand)
    by_hour = differences_by_hour(differences)
    eia_r = r_eia(aligned, filled, gap_hours(periods["fuel"]))
    result = {
        "by_hour": by_hour,
        "split": differences_split(differences),
        "r": r_comparison(caiso_r(caiso, demand)["r_caiso_mw"], eia_r),
        "response": demand_response_comparison(aligned, demand, build_demand_response(demand_days)),
        "limit": agreement_limit(by_hour),
    }
    log = {"task": "S1g", "phase": "D"}
    for term, table in by_hour.items():
        log[f"d1_{term}"] = _table(table, f"caiso_d1_{term}.csv")
    for key, name in (("split", "d1_split"), ("r", "d2_r"), ("response", "d3_demand_response"), ("limit", "d_rule")):
        log[name] = _table(result[key], f"caiso_{name}.csv")
    body = "\n\n".join(f"### {title}\n\n{markdown_table(table)}" for title, table in phase_d_sections(result))
    atomic.write_text(body + "\n", config.CAISO_PHASE_D_REPORT)
    eia930.write_json(log, config.CAISO_PHASE_D_LOG)
    return result
