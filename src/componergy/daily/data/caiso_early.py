import datetime
import email.utils
import hashlib
import os
import re
import time

import numpy as np
import pandas as pd

from componergy.daily import config
from componergy.daily.data import caiso_early_probe, caiso_fuel, eia930, fetch, outcomes

FIRST_YEAR = 2010
LAST_YEAR = 2017
GATE_YEARS = tuple(range(2010, 2016))
ARCHIVE_YEARS = tuple(range(2010, 2016))
GITHUB_YEARS = (2016, 2017)
CHECK_YEARS = (2018, 2019)
ARCHIVE_SOURCE = "renewables_watch_archive"
GITHUB_SOURCE = "github_california_renewables"
IMPUTED_DATES = (datetime.date(2011, 6, 30), datetime.date(2011, 11, 6), datetime.date(2017, 3, 12))
FILLED_HOURS_IDENTIFIABLE = True
LINK_COLUMNS = ("thermal", "imports")
KEPT_COLUMNS = ("thermal", "imports", "hydro", "nuclear", "renewables")
SUPPLY_SIDE = ("natural_gas", "coal", "imports", "batteries")
SHIFTS = (-2, -1, 0, 1, 2)
EIA_SHIFTS = tuple(range(-8, 9))
EIA_WINDOW = (datetime.date(2015, 7, 1), datetime.date(2015, 9, 30))
LINK_TOLERANCE_MW = 1.0
LINK_MIN_SHARE = 0.99
LEVEL_LIMIT_MW = 200.0
SLOPE_LIMIT_MW_PER_C = 50.0
MIN_EVENING_SHARE = 0.95
MIN_SUMMERS = 5
REQUIRED_SUMMER = 2014
MIN_SECONDS = 5.0
DEFAULT_WAIT = 60
RETRIES = 3
REFUSALS = (401, 403)
CDX_URL = (
    "https://web.archive.org/cdx/search/cdx?url=content.caiso.com/green/renewrpt/"
    "&matchType=prefix&filter=statuscode:200&fl=timestamp,original&to=20251231"
)
REPLAY_URL = "https://web.archive.org/web/{stamp}id_/{original}"
REPLAY = re.compile(r"/web/(\d{14})id_/.*?/(\d{8})_DailyRenewablesWatch\.txt$", re.IGNORECASE)
WATCH_NAME = re.compile(r"/(\d{8})_DailyRenewablesWatch\.txt$", re.IGNORECASE)
GITHUB_URL = "https://raw.githubusercontent.com/dlevonian/california_renewables/HEAD/{name}"
GITHUB_FILES = ("caiso_final.csv", "preprocess.ipynb", "README.md", "20170313_DailyRenewablesWatch_SAMPLE.txt")
HTML_ALLOWED = ("README.md",)
URL_DATE = re.compile(r"(?<!\d)(\d{4})\d{4}(?:\d{6})?(?!\d)")
FILE_DATE = re.compile(r"^\s*(\d{1,2})/(\d{1,2})/(\d{2,4})(?!\d)")
RESOURCES = ("renewables", "nuclear", "thermal", "imports", "hydro")
HOURS = tuple(range(1, 25))


class Refused(caiso_fuel.Stop):
    pass


def check_url(url):
    if any(int(match.group(1)) >= config.HOLDOUT_YEAR for match in URL_DATE.finditer(url)):
        raise caiso_fuel.Stop(f"request refused, it names {config.HOLDOUT_YEAR} or later: {url}")
    return url


def check_day(day):
    if day.year >= config.HOLDOUT_YEAR:
        raise caiso_fuel.Stop(f"date {day.isoformat()} is in {config.HOLDOUT_YEAR} or later")
    return day


class Gate(caiso_fuel.Gate):
    def __init__(self, user_agent, session=None, sleep=time.sleep, clock=time.monotonic):
        super().__init__(user_agent, session=session, sleep=sleep, clock=clock, log_path=config.S1J_DOWNLOAD_LOG)
        self.hosts = eia930.read_json(config.S1J_ROBOTS_LOG)
        self.client.delay = MIN_SECONDS

    def _save(self):
        eia930.write_json(self.hosts, config.S1J_ROBOTS_LOG)

    def _send(self, url):
        check_url(url)
        return super()._send(url)


def update_log(key, name, value):
    log = eia930.read_json(config.S1J_DOWNLOAD_LOG)
    log.setdefault(key, {})[name] = value
    eia930.write_json(log, config.S1J_DOWNLOAD_LOG)


def close_route(host, reason):
    update_log("closed", host, reason)
    raise Refused(f"route to {host} closed: {reason}")


def require_open(host):
    reason = eia930.read_json(config.S1J_DOWNLOAD_LOG).get("closed", {}).get(host)
    if reason:
        raise Refused(f"route to {host} closed: {reason}")


def retry_after(headers):
    value = {key.lower(): item for key, item in headers.items()}.get("retry-after", "").strip()
    if value.isdigit():
        return int(value)
    try:
        when = email.utils.parsedate_to_datetime(value)
        return max(0.0, (when - datetime.datetime.now(datetime.timezone.utc)).total_seconds())
    except (TypeError, ValueError):
        return DEFAULT_WAIT


def open_host(gate, host):
    try:
        gate.check_host(host)
    except caiso_fuel.Transient:
        raise
    except caiso_fuel.Stop as exc:
        if re.search(r"HTTP (401|403|429)\b", str(exc)):
            close_route(host, str(exc))
        raise


def request(gate, url, sleep):
    host = caiso_fuel.host_of(check_url(url))
    require_open(host)
    failure = None
    for attempt in range(RETRIES + 1):
        wait = DEFAULT_WAIT
        try:
            open_host(gate, host)
            response = gate.get(url)
        except caiso_fuel.Transient as exc:
            failure = str(exc)
        except Refused:
            raise
        except caiso_fuel.Stop as exc:
            if "robots.txt disallows" in str(exc):
                close_route(host, str(exc))
            raise
        else:
            status = response["status"]
            if status in REFUSALS:
                close_route(host, f"HTTP {status}")
            if status != 429 and status < 500:
                return response
            failure = f"HTTP {status}"
            wait = retry_after(response["headers"])
        if attempt < RETRIES:
            sleep(wait)
    if failure == "HTTP 429":
        close_route(host, "repeated HTTP 429")
    raise caiso_fuel.Stop(f"{url}: {failure} after {RETRIES + 1} attempts; run again later to resume")


def usable(name, response):
    if response["status"] != 200:
        return f"HTTP {response['status']}"
    body = response["body"]
    if not body.strip():
        return "empty body"
    if name not in HTML_ALLOWED and body.lstrip().startswith(b"<"):
        return "HTML page"
    return None


def save(path, name, response, extra=None):
    body = response["body"]
    headers = {key.lower(): value for key, value in response["headers"].items()}
    fetch.record(
        {
            "name": name,
            "url": response["url"],
            "destination": fetch._repo_relative(path),
            "bytes": len(body),
            "sha256": hashlib.sha256(body).hexdigest(),
            "downloaded_at": eia930._now_utc(),
            "etag": headers.get("etag"),
            "last_modified": headers.get("last-modified"),
            **(extra or {}),
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    tmp_path.write_bytes(body)
    os.replace(tmp_path, path)


def season_day(stamp):
    try:
        day = datetime.datetime.strptime(stamp, "%Y%m%d").date()
    except ValueError:
        return None
    if FIRST_YEAR <= day.year <= LAST_YEAR and day.month in config.SEASON_MONTHS:
        return day
    return None


def listing_dates():
    path = config.CAISO_EARLY_LISTING_PATH
    if not path.is_file():
        raise caiso_fuel.Stop(f"the S1i archive listing is missing: {path}")
    days = set()
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = WATCH_NAME.search(line.strip())
        if match and season_day(match.group(1)):
            days.add(season_day(match.group(1)))
    return sorted(days)


def read_captures(text):
    captures = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) != 2:
            continue
        stamp, original = parts
        match = WATCH_NAME.search(original)
        day = season_day(match.group(1)) if match else None
        if day is None:
            continue
        check_url(REPLAY_URL.format(stamp=stamp, original=original))
        captures.setdefault(day, []).append((stamp, original))
    return captures


def choose_capture(day, captures):
    after = (day + datetime.timedelta(days=1)).strftime("%Y%m%d")
    later = [capture for capture in captures if capture[0][:8] >= after]
    return min(later) if later else max(captures)


def fetch_captures(gate, sleep):
    path = config.CAISO_EARLY_CAPTURES_PATH
    if not path.is_file():
        response = request(gate, CDX_URL, sleep)
        reason = usable(path.name, response)
        if reason:
            raise caiso_fuel.Stop(f"the capture listing could not be read: {reason}")
        save(path, "caiso renewables watch capture listing", response)
    return read_captures(path.read_text(encoding="utf-8", errors="replace"))


def watch_path(day):
    return config.CAISO_EARLY_ARCHIVE_DIR / f"{check_day(day):%Y%m%d}_DailyRenewablesWatch.txt"


def fetch_watch(gate, day, captures, sleep):
    path = watch_path(day)
    if path.is_file():
        return path
    if day.isoformat() in eia930.read_json(config.S1J_DOWNLOAD_LOG).get("missing", {}):
        return None
    if not captures.get(day):
        update_log("missing", day.isoformat(), "no capture listed")
        return None
    stamp, original = choose_capture(day, captures[day])
    response = request(gate, REPLAY_URL.format(stamp=stamp, original=original), sleep)
    reason = usable(path.name, response)
    served = REPLAY.search(response["url"])
    if reason is None and (served is None or served.group(2) != day.strftime("%Y%m%d")):
        reason = "redirected away from the raw capture of this date"
    if reason:
        update_log("missing", day.isoformat(), reason)
        return None
    extra = {"capture_timestamp": served.group(1), "requested_capture_timestamp": stamp}
    save(path, f"caiso renewables watch {day.isoformat()}", response, extra)
    return path


def fetch_github(gate, sleep):
    for name in GITHUB_FILES:
        path = config.CAISO_EARLY_GITHUB_DIR / name
        if path.is_file():
            continue
        response = request(gate, GITHUB_URL.format(name=name), sleep)
        reason = usable(name, response)
        if reason:
            raise caiso_fuel.Stop(f"GitHub file {name}: {reason}")
        save(path, f"github california_renewables {name}", response)


def cells(line):
    return [token for token in re.split(r"\t+|\s{2,}", line.strip()) if token]


def tables(text):
    found = []
    current = None
    for line in text.splitlines():
        tokens = cells(line)
        if not tokens:
            continue
        if tokens[0].lower() == "hour":
            current = {"columns": [token.lower() for token in tokens[1:]], "rows": []}
            found.append(current)
        elif current is not None and caiso_early_probe.HOUR_LABEL.match(tokens[0]):
            current["rows"].append(tokens)
        else:
            current = None
    return found


def file_date(text):
    for line in text.splitlines():
        if not line.strip():
            continue
        match = FILE_DATE.match(line)
        if not match:
            return None
        month, day, year = (int(part) for part in match.groups())
        try:
            return check_day(datetime.date(year + 2000 if year < 100 else year, month, day))
        except ValueError:
            return None
    return None


def parse_watch(text):
    found = tables(text)
    chosen = [table for table in found if {"thermal", "imports"} & set(table["columns"])]
    table = chosen[0] if len(chosen) == 1 else {"columns": [], "rows": []}
    columns = table["columns"]
    values = pd.DataFrame(np.nan, index=pd.Index(HOURS, name="label"), columns=list(RESOURCES))
    bad = {name: 0 for name in RESOURCES}
    labels = []
    short_rows = 0
    for row in table["rows"]:
        if not row[0].isdigit() or int(row[0]) not in HOURS or int(row[0]) in labels:
            continue
        labels.append(int(row[0]))
        aligned = len(row) == len(columns) + 1
        short_rows += 0 if aligned else 1
        for name in RESOURCES:
            if name not in columns:
                continue
            cell = row[columns.index(name) + 1] if aligned else ""
            if caiso_early_probe.NUMBER.match(cell):
                values.loc[int(row[0]), name] = float(cell)
            else:
                bad[name] += 1
    return {
        "date": file_date(text),
        "columns": columns,
        "headers": [table["columns"] for table in found],
        "rows": len(table["rows"]),
        "labels": labels,
        "values": values,
        "non_numeric": bad,
        "rows_with_other_cell_count": short_rows,
    }


def structure_problem(parsed):
    absent = [name for name in RESOURCES if name not in parsed["columns"]]
    if absent:
        return f"columns absent: {absent}"
    if parsed["rows"] != len(HOURS) or sorted(parsed["labels"]) != list(HOURS):
        return f"{parsed['rows']} rows, not 24 hourly rows labelled 1 to 24"
    return None


def gate_days():
    return [datetime.date(year, 7, 15) for year in GATE_YEARS]


def structure_gate(gate, captures, sleep):
    results = []
    for day in gate_days():
        path = fetch_watch(gate, day, captures, sleep)
        if path is None:
            results.append({"date": day.isoformat(), "problem": "no file obtained", "headers": []})
            continue
        parsed = parse_watch(caiso_early_probe.decode(path))
        results.append(
            {
                "date": day.isoformat(),
                "problem": structure_problem(parsed),
                "headers": parsed["headers"],
                "rows": parsed["rows"],
                "non_numeric": parsed["non_numeric"],
                "rows_with_other_cell_count": parsed["rows_with_other_cell_count"],
            }
        )
    log = eia930.read_json(config.S1J_DOWNLOAD_LOG)
    if "structure_gate" not in log:
        log["structure_gate"] = {"checked_at": eia930._now_utc(), "files": results}
        eia930.write_json(log, config.S1J_DOWNLOAD_LOG)
    return results


def coverage_of_files(days):
    missing = eia930.read_json(config.S1J_DOWNLOAD_LOG).get("missing", {})
    rows = []
    for year in range(FIRST_YEAR, LAST_YEAR + 1):
        inside = [day for day in days if day.year == year]
        rows.append(
            {
                "year": year,
                "listed": len(inside),
                "on_disk": sum(watch_path(day).is_file() for day in inside),
                "missing": sum(day.isoformat() in missing for day in inside),
            }
        )
    return pd.DataFrame(rows)


def download(environ=None, session=None, sleep=time.sleep, clock=time.monotonic, progress=None):
    report = progress or (lambda message: None)
    days = listing_dates()
    gate = Gate(caiso_fuel.user_agent_from_env(environ), session=session, sleep=sleep, clock=clock)
    captures = fetch_captures(gate, sleep)
    results = structure_gate(gate, captures, sleep)
    for item in results:
        report(f"[gate] {item['date']}: {item['problem'] or 'ok'}; rows {item.get('rows')}; non-numeric {item.get('non_numeric')}")
        report(f"[gate]   headers {item['headers']}")
    if any(item["problem"] for item in results):
        raise caiso_fuel.Stop("structure gate failed; bulk download not started")
    report("[gate] PASS")
    fetch_github(gate, sleep)
    report("[github] 4 files on disk")
    for done, day in enumerate(days, start=1):
        fetch_watch(gate, day, captures, sleep)
        if done % 25 == 0 or done == len(days):
            report(f"[archive] {done}/{len(days)}")
    return coverage_of_files(days)


def season_days(first=FIRST_YEAR, last=LAST_YEAR):
    return outcomes.jjas_days(first, last)


def in_season(index, years):
    return np.asarray(index.month.isin(config.SEASON_MONTHS) & index.year.isin(years))


def hour_index(day, labels):
    return pd.DatetimeIndex(pd.Timestamp(day) + pd.to_timedelta(np.asarray(labels) - 1, unit="h"))


def load_archive(days=None):
    days = season_days() if days is None else pd.DatetimeIndex(days)
    frames = []
    counts = {}
    for stamp in days:
        day = check_day(stamp.date())
        path = watch_path(day)
        if not path.is_file():
            continue
        row = counts.setdefault(
            day.year,
            {"files": 0, "wrong_date": 0, "no_date_line": 0, "not_24_rows": 0, "short_rows": 0, **{f"bad_{n}": 0 for n in RESOURCES}},
        )
        row["files"] += 1
        parsed = parse_watch(caiso_early_probe.decode(path))
        if parsed["date"] is None:
            row["no_date_line"] += 1
        elif parsed["date"] != day:
            row["wrong_date"] += 1
            continue
        row["not_24_rows"] += int(structure_problem(parsed) is not None)
        row["short_rows"] += parsed["rows_with_other_cell_count"]
        for name in RESOURCES:
            row[f"bad_{name}"] += parsed["non_numeric"][name]
        frames.append(parsed["values"].set_axis(hour_index(day, parsed["values"].index)))
    if not frames:
        raise caiso_fuel.Stop("no Renewables Watch file on disk")
    hourly = pd.concat(frames).sort_index()
    table = pd.DataFrame([{"year": year, **row} for year, row in sorted(counts.items())])
    return hourly, table


def number_or_nan(series):
    text = series.str.strip()
    return pd.to_numeric(text.where(text.str.match(caiso_early_probe.NUMBER.pattern)), errors="coerce").astype(float)


def load_github(path=None):
    path = config.CAISO_EARLY_GITHUB_DIR / GITHUB_FILES[0] if path is None else path
    upper = [name.upper() for name in RESOURCES]
    raw = pd.read_csv(path, usecols=["DATE", "HOUR", *upper], dtype=str, keep_default_na=False)
    day = pd.to_datetime(raw["DATE"].str.strip(), format="%Y%m%d", errors="coerce")
    if (day.dt.year >= config.HOLDOUT_YEAR).any():
        raise caiso_fuel.Stop(f"the GitHub table holds a date in {config.HOLDOUT_YEAR} or later")
    hour = pd.to_numeric(raw["HOUR"].str.strip(), errors="coerce")
    valid = day.notna() & hour.isin(HOURS)
    values = pd.DataFrame({name: number_or_nan(raw[name.upper()]) for name in RESOURCES})[valid]
    values.index = pd.DatetimeIndex(day[valid] + pd.to_timedelta(hour[valid] - 1, unit="h"))
    exact = values.reset_index().duplicated().to_numpy()
    values = values[~exact]
    conflicting = values.index.duplicated(keep=False)
    conflicting_hours = int(values.index[conflicting].nunique())
    values.loc[conflicting] = np.nan
    values = values[~values.index.duplicated()].sort_index()
    values = values[in_season(values.index, range(FIRST_YEAR, CHECK_YEARS[-1] + 1))]
    bad = values.isna().groupby(values.index.year).sum().add_prefix("bad_")
    bad.insert(0, "hours", values.groupby(values.index.year).size())
    counts = {
        "unreadable_rows": int((~valid).sum()),
        "exact_duplicates": int(exact.sum()),
        "conflicting_hours": conflicting_hours,
    }
    return values, counts, bad.rename_axis("year").reset_index()


def mask_imputed(frame):
    masked = frame.copy()
    masked.loc[np.isin(frame.index.date, IMPUTED_DATES)] = np.nan
    return masked


def shifted(frame, hours):
    return frame.set_axis(frame.index + pd.Timedelta(hours=hours))


def evening_values(series, days):
    inside = series[series.index.hour.isin(outcomes.EVENING_HOURS)]
    grouped = inside.groupby(inside.index.normalize())
    return grouped.mean()[grouped.count() == len(outcomes.EVENING_HOURS)].reindex(days)


def evening_table(hourly, days):
    table = pd.DataFrame(index=days)
    table["R_early"] = evening_values(hourly["thermal"] + hourly["imports"], days)
    for name in KEPT_COLUMNS:
        table[name] = evening_values(hourly[name], days)
    return table


def shift_match(reference, other, shifts):
    correlations, hours = caiso_fuel.shift_correlations(
        outcomes.hourly_change(reference), outcomes.hourly_change(other), shifts
    )
    return caiso_fuel.best_shift(correlations), correlations, hours


def clock_table(supply, github):
    total = github["thermal"] + github["imports"]
    rows = []
    for year in CHECK_YEARS:
        best, correlations, hours = shift_match(supply[in_season(supply.index, [year])], total, SHIFTS)
        rows.append({"year": year, "hours": hours, **{f"r({k:+d})": round(correlations[k], 4) for k in SHIFTS}, "best_shift": best})
    return pd.DataFrame(rows)


def clock_convention(table):
    values = set(table["best_shift"])
    if len(values) != 1 or table["best_shift"].isna().any():
        return None
    return int(values.pop())


def share_within(reference, other, shift):
    pairs = pd.concat([reference, shifted(other, shift).reindex(reference.index)], axis=1).dropna()
    difference = (pairs.iloc[:, 0] - pairs.iloc[:, 1]).abs()
    return float((difference <= LINK_TOLERANCE_MW + 1e-9).mean()) if len(pairs) else np.nan, len(pairs)


def link_table(archive, github):
    rows = []
    for year in ARCHIVE_YEARS:
        for name in LINK_COLUMNS:
            reference = archive.loc[in_season(archive.index, [year]), name]
            best, _, _ = shift_match(reference, github[name], SHIFTS)
            share, common = share_within(reference, github[name], 0)
            share_best = np.nan if best is None else share_within(reference, github[name], best)[0]
            rows.append(
                {"year": year, "column": name, "common_hours": common, "best_shift": best, "share_shift0": share, "share_best": share_best}
            )
    return pd.DataFrame(rows)


def level_differences(r_early, supply_evening):
    return (r_early - supply_evening.reindex(r_early.index)).dropna()


def level_table(difference):
    rows = []
    for year in CHECK_YEARS:
        group = difference[difference.index.year == year]
        rows.append(
            {
                "year": year,
                "days": len(group),
                "median_mw": float(group.median()),
                "median_abs_mw": float(group.abs().median()),
                "p90_abs_mw": float(group.abs().quantile(0.9)),
            }
        )
    return pd.DataFrame(rows)


def load_heat():
    frame = pd.read_csv(config.INDICES_DAILY_PATH, usecols=["date", "H1"], parse_dates=["date"])
    return frame.set_index("date")["H1"].sort_index()


def heat_slope(difference, heat):
    pairs = pd.concat([difference.rename("difference"), heat.reindex(difference.index).rename("H1")], axis=1).dropna()
    years = pairs.index.year.to_numpy()
    x = np.column_stack([(years == year).astype(float) for year in np.unique(years)] + [pairs["H1"].to_numpy(dtype=float)])
    y = pairs["difference"].to_numpy(dtype=float)
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    residual = y - x @ beta
    variance = float(residual @ residual) / (len(y) - x.shape[1])
    error = float(np.sqrt(variance * np.linalg.inv(x.T @ x)[-1, -1]))
    return {"days": len(pairs), "slope_mw_per_c": float(beta[-1]), "se_mw_per_c": error}


def eia_check(imports, net_imports):
    days = pd.date_range(*EIA_WINDOW, freq="D")
    reference = net_imports[np.isin(net_imports.index.normalize(), days)]
    best, correlations, hours = shift_match(reference, imports, EIA_SHIFTS)
    if best is None:
        return {"hours": hours, "best_shift": None, "correlation": None, "median_abs_difference_mw": None}
    pairs = pd.concat([reference, shifted(imports, best).reindex(reference.index)], axis=1).dropna()
    return {
        "hours": len(pairs),
        "best_shift": best,
        "correlation": round(correlations[best], 4),
        "median_abs_difference_mw": float((pairs.iloc[:, 0] - pairs.iloc[:, 1]).abs().median()),
    }


def load_supply():
    frame = pd.read_csv(config.CAISO_HOURLY_PATH, usecols=["utc_time", *SUPPLY_SIDE], parse_dates=["utc_time"])
    total = caiso_fuel.parts_sum(frame, SUPPLY_SIDE)
    total.index = caiso_fuel.local_start(pd.DatetimeIndex(frame["utc_time"]))
    return total.sort_index()


def load_supply_evening():
    frame = pd.read_csv(config.OUTCOMES_DAILY_PATH, usecols=["date", "O5_supply"], parse_dates=["date"])
    return frame.set_index("date")["O5_supply"].sort_index()


def load_net_imports():
    series = -caiso_fuel.eia_table()["interchange"]
    series.index = caiso_fuel.local_start(series.index)
    return series[~series.index.duplicated()].sort_index()


def coverage_table(sources):
    rows = []
    for year in range(FIRST_YEAR, LAST_YEAR + 1):
        row = {"year": year, "season_days": int((sources[ARCHIVE_SOURCE].index.year == year).sum())}
        for name, table in sources.items():
            row[f"valid_{name}"] = int(table.loc[table.index.year == year, "R_early"].notna().sum())
        rows.append(row)
    return pd.DataFrame(rows)


def github_admitted(link_passed):
    return bool(link_passed and FILLED_HOURS_IDENTIFIABLE)


def summer_table(coverage, link_passed):
    rows = []
    for item in coverage.to_dict("records"):
        year = item["year"]
        source = ARCHIVE_SOURCE if year in ARCHIVE_YEARS else GITHUB_SOURCE
        valid = item[f"valid_{source}"]
        share = valid / item["season_days"]
        usable_source = source == ARCHIVE_SOURCE or github_admitted(link_passed)
        rows.append(
            {
                "year": year,
                "source": source,
                "valid_evenings": valid,
                "share": round(share, 4),
                "enters": bool(usable_source and share >= MIN_EVENING_SHARE),
            }
        )
    return pd.DataFrame(rows)


def link_passes(link):
    return bool(((link["best_shift"] == 0) & (link["share_shift0"] >= LINK_MIN_SHARE)).all())


def gates(clock, link, level, slope, summers):
    entering = [int(year) for year in summers.loc[summers["enters"], "year"]]
    return {
        "J1": link_passes(link),
        "J2": clock_convention(clock) is not None,
        "J3": bool((level["median_abs_mw"] <= LEVEL_LIMIT_MW).all() and (level["days"] > 0).all()),
        "J4": bool(abs(slope["slope_mw_per_c"]) <= SLOPE_LIMIT_MW_PER_C),
        "J5": len(entering) == len(summers),
        "J6": len(entering) >= MIN_SUMMERS and REQUIRED_SUMMER in entering,
    }


def early_outcomes(sources, link_passed):
    parts = []
    for name, years in ((ARCHIVE_SOURCE, ARCHIVE_YEARS), (GITHUB_SOURCE, GITHUB_YEARS)):
        if name == GITHUB_SOURCE and not github_admitted(link_passed):
            continue
        table = sources[name]
        table = table[table.index.year.isin(years)].copy()
        table.insert(0, "source", name)
        parts.append(table)
    out = pd.concat(parts)
    out.insert(0, "date", out.index.strftime("%Y-%m-%d"))
    return out.reset_index(drop=True)


def evaluate(archive, github, supply, supply_evening, heat, net_imports):
    clock = clock_table(supply, github)
    shift = clock_convention(clock)
    if shift is None:
        raise caiso_fuel.Stop(f"K2 best shift differs between years, no hour convention:\n{clock.to_string(index=False)}")
    days = season_days()
    sources = {
        ARCHIVE_SOURCE: evening_table(shifted(archive, shift), days),
        GITHUB_SOURCE: evening_table(shifted(mask_imputed(github), shift), days),
    }
    link = link_table(archive, github)
    link_passed = link_passes(link)
    check_days = season_days(CHECK_YEARS[0], CHECK_YEARS[-1])
    r_check = evening_values(shifted(github["thermal"] + github["imports"], shift), check_days)
    difference = level_differences(r_check, supply_evening)
    level = level_table(difference)
    slope = heat_slope(difference, heat)
    coverage = coverage_table(sources)
    summers = summer_table(coverage, link_passed)
    return {
        "hour_shift": shift,
        "K1": coverage,
        "K2": clock,
        "K3": link,
        "K4": level,
        "K5": slope,
        "K6": eia_check(shifted(archive, shift)["imports"], net_imports),
        "summers": summers,
        "gates": gates(clock, link, level, slope, summers),
        "outcomes": early_outcomes(sources, link_passed),
    }


def build():
    archive, archive_counts = load_archive()
    github, github_counts, github_bad = load_github()
    result = evaluate(archive, github, load_supply(), load_supply_evening(), load_heat(), load_net_imports())
    result.update({"archive_counts": archive_counts, "github_counts": github_counts, "github_bad": github_bad})
    return result
