import hashlib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from shapely.geometry import Point

from componergy.daily import config
from componergy.daily.data import atomic

GROUP_A = ("SHA", "ORO", "BER", "ALM", "FOL", "BUL", "NML", "DNP", "EXC", "MIL", "CMN", "PNF", "ISB")
GROUP_B = ("UNV", "WHI", "HHL", "BLB", "INV", "FMD", "CFW", "HTH", "NHG", "PAR", "BUC", "HID", "TRM", "SCC")
PANEL = GROUP_A + GROUP_B
SNL = "SNL"
SWV = "SWV"
SAN_LUIS_DUPLICATES = ("LUS", "SLF")
FILE_IDS = PANEL + (SNL, SWV)
PRODUCT_IDS = PANEL + (SNL,)

HEADER = ["STATION_ID", "DURATION", "SENSOR_NUMBER", "SENSOR_TYPE", "DATE TIME", "OBS DATE", "VALUE", "DATA_FLAG", "UNITS"]
DATE_FORMAT = "%Y%m%d %H%M"
LAST_DAY = pd.Timestamp("2025-12-31")
LAST_OBS_DAY = pd.Timestamp("2026-01-01")
FIRST_DAY = pd.Timestamp("1990-01-01")
DAYS = pd.date_range(FIRST_DAY, LAST_DAY, freq="D")

M_WINDOW = (pd.Timestamp("1991-01-01"), pd.Timestamp("2020-12-31"))
M_MIN_COUNT = 3653
P_QUANTILE = 0.995
R_QUANTILES = (0.005, 0.995)
LOW_FRACTION = 0.05
HIGH_FACTOR = 1.15
SPIKE_FRACTION = 0.10
SPIKE_AB_FRACTION = 0.05
SPIKE_MAX_PASSES = 3
FILL_DAYS = 7
FILL_DAYS_NOBER = 31
LOW_RUN_MIN_DAYS = 3
COMPLETE_SHARE = 0.99
BASELINE_DEFAULT = (1991, 2020)
BASELINE_EXPECTED = (2001, 2025)
BASELINE_MIN_YEARS = 20
BASELINE_LAST_YEAR = 2025
ADMISSION_YEARS = tuple(range(2001, 2026))
ALL_YEARS = tuple(range(1990, 2026))
DUPLICATE_KM = 2.0
NEAR_MASK_KM = 10.0
LAT_RANGE = (32.0, 42.5)
LON_RANGE = (-125.0, -114.0)
ANALYSIS_WINDOW = (pd.Timestamp("2001-01-01"), pd.Timestamp("2025-12-31"))
SWV_WINDOW = (pd.Timestamp("2021-10-01"), pd.Timestamp("2025-12-31"))
EXPLORATORY_REMOVED = {"HTH": 22, "INV": 19, "PAR": 36, "CMN": 31, "ALM": 24}
EXPLORATORY_OTHERS_RANGE = (0, 12)

KNOWN_REAL = (
    ("ORO", "1997-01-01"),
    ("ORO", "2017-02-09"),
    ("ORO", "2017-02-10"),
    ("ORO", "2017-02-11"),
    ("SHA", "1997-01-01"),
    ("BER", "1997-01-27"),
)
KNOWN_ERRORS = (
    ("ALM", "2020-04-04"),
    ("WHI", "1990-04-02"),
    ("HTH", "1999-07-01"),
    ("BER", "2000-02-14"),
    ("PAR", "1992-01-20"),
)
GLITCH_STATIONS = ("BUC", "HID", "ISB", "NHG", "PNF", "SCC", "TRM")
GLITCH_WINDOW = (pd.Timestamp("1990-09-09"), pd.Timestamp("1990-09-22"))

ACCESS = "manual browser download"
ACCESS_DATES = "2026-12-02 to 2026-12-03"

RAW_DIR = config.DATA_RAW / "cdec"
REPORT_PDF = RAW_DIR / "meta" / "cdec_daily_reservoir_stations.pdf"
MASK_PATH = config.DATA_INTERMEDIATE / "huc4_ca_mask.geojson"
MANIFEST_PATH = config.DOCS_DAILY / "cdec_manual_manifest.json"
LEDGER_PATH = config.DOCS_DAILY / "forking_paths.md"
LOG_PATH = config.OUT_LOGS / "s1e_cdec_offline.json"
FIGURE_PATH = config.OUT_FIGURES / "cdec_storage_overview.png"
DAILY_PATH = config.DATA_PROCESSED / "cdec_storage_daily.csv"
FILLED_PATH = config.DATA_PROCESSED / "cdec_storage_filled.csv"
TOTAL_PATH = config.DATA_PROCESSED / "cdec_storage_total.csv"
BASELINE_PATH = config.DATA_PROCESSED / "cdec_baseline.json"
PROCESSED_CSVS = (DAILY_PATH, FILLED_PATH, TOTAL_PATH)
TABLES = {
    name: config.OUT_TABLES / f"cdec_{name}.csv"
    for name in (
        "station_meta",
        "in_mask_not_in_panel",
        "panel_capacity",
        "near_mask",
        "removed",
        "low_runs",
        "cleaning_counts",
        "annual_max",
        "completeness",
    )
}

CA_COUNTIES = (
    "ALAMEDA", "ALPINE", "AMADOR", "BUTTE", "CALAVERAS", "COLUSA", "CONTRA COSTA", "DEL NORTE", "EL DORADO", "FRESNO",
    "GLENN", "HUMBOLDT", "IMPERIAL", "INYO", "KERN", "KINGS", "LAKE", "LASSEN", "LOS ANGELES", "MADERA", "MARIN",
    "MARIPOSA", "MENDOCINO", "MERCED", "MODOC", "MONO", "MONTEREY", "NAPA", "NEVADA", "ORANGE", "PLACER", "PLUMAS",
    "RIVERSIDE", "SACRAMENTO", "SAN BENITO", "SAN BERNARDINO", "SAN DIEGO", "SAN FRANCISCO", "SAN JOAQUIN",
    "SAN LUIS OBISPO", "SAN MATEO", "SANTA BARBARA", "SANTA CLARA", "SANTA CRUZ", "SHASTA", "SIERRA", "SISKIYOU",
    "SOLANO", "SONOMA", "STANISLAUS", "SUTTER", "TEHAMA", "TRINITY", "TULARE", "TUOLUMNE", "VENTURA", "YOLO", "YUBA",
)
NO_COUNTY = "none specified"

MAIN_LINE = re.compile(
    r"^(?P<name>.*?)\s*(?<![A-Z0-9])(?P<id>[A-Z0-9]{3})\s+(?P<elev>-?\d+)\s+(?P<lat>-?\d+\.\d+)\s*(?P<lon>-?\d+\.\d+)(?P<rest>.*)$"
)
STATION_LIKE = re.compile(r"\d+\.\d{3,}\s*-?\d+\.\d{3,}")
PAGE_HEADER = re.compile(r"^\s*STATION\s+ID\s+LATITUDE\s+LONGITUDE\s+COUNTY\s+OPERATOR")
BASIN_LINE = re.compile(r"^ \S")
SEGMENT = re.compile(r"\S+(?: \S+)*")
NUMBER = re.compile(r"^[+-]?(\d+(\.\d*)?|\.\d+)$")


class StopCondition(Exception):
    pass


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def relative(path):
    path = Path(path)
    try:
        return path.resolve().relative_to(config.REPO_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def check_file_set(raw_dir, expected=FILE_IDS):
    found = {p.name for p in Path(raw_dir).iterdir() if p.suffix.lower() == ".csv"}
    wanted = {f"{station}.csv" for station in expected}
    if found != wanted:
        raise StopCondition(f"CSV set differs: extra {sorted(found - wanted)}, missing {sorted(wanted - found)}")
    return [Path(raw_dir) / f"{station}.csv" for station in expected]


def input_files(raw_dir):
    raw_dir = Path(raw_dir)
    csvs = sorted(p for p in raw_dir.iterdir() if p.suffix.lower() == ".csv")
    pdfs = sorted(p for p in raw_dir.rglob("*") if p.suffix.lower() == ".pdf")
    return csvs + pdfs


def manifest_entries(raw_dir):
    return [
        {
            "path": relative(path),
            "bytes": path.stat().st_size,
            "sha256": sha256_of(path),
            "access": ACCESS,
            "access_dates": ACCESS_DATES,
        }
        for path in input_files(raw_dir)
    ]


def write_manifest(entries, path):
    path = Path(path)
    if path.exists():
        previous = {e["path"]: e for e in json.loads(path.read_text(encoding="utf-8"))}
        current = {e["path"]: e for e in entries}
        differing = sorted(
            name
            for name in set(previous) | set(current)
            if name not in previous or name not in current or previous[name]["sha256"] != current[name]["sha256"]
        )
        if differing:
            raise StopCondition(f"files differ from {path.name}: {differing}")
        return False
    atomic.write_text(json.dumps(entries, indent=2) + "\n", path)
    return True


def check_header(path):
    with open(path, "r", encoding="utf-8-sig", newline="") as handle:
        line = handle.readline().rstrip("\r\n")
    fields = [f.strip().strip('"') for f in line.split(",")]
    if fields != HEADER:
        raise StopCondition(f"{Path(path).name}: unexpected header")


def read_dates(path):
    return pd.read_csv(path, usecols=["DATE TIME", "OBS DATE"], dtype=str, keep_default_na=False, encoding="utf-8-sig")


def date_guard(paths):
    violations = []
    obs_next_year = {}
    for path in paths:
        name = Path(path).name
        dates = read_dates(path)
        for column, limit in (("DATE TIME", LAST_DAY), ("OBS DATE", LAST_OBS_DAY)):
            parsed = pd.to_datetime(dates[column], format=DATE_FORMAT, errors="coerce").dt.normalize()
            if parsed.isna().any():
                violations.append(f"{name}: unreadable {column}")
                continue
            late = parsed[parsed > limit]
            if len(late):
                violations.append(f"{name}: {late.min():%Y-%m-%d}")
            if column == "OBS DATE":
                obs_next_year[Path(path).stem] = int((parsed == LAST_OBS_DAY).sum())
    if violations:
        raise StopCondition("R7 date guard: " + "; ".join(violations))
    return obs_next_year


def read_table(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def is_missing_text(text):
    return text in ("", "---")


def parse_value(text, station, day):
    text = text.strip()
    if is_missing_text(text):
        return np.nan
    stripped = text.replace(",", "")
    if not NUMBER.match(stripped):
        raise StopCondition(f"{station} {day:%Y-%m-%d}: non-numeric VALUE {text!r}")
    return float(stripped)


def load_station(path, station):
    table = read_table(path)
    for column, expected in (("STATION_ID", station), ("DURATION", "D"), ("SENSOR_NUMBER", "15")):
        if not (table[column].str.strip() == expected).all():
            raise StopCondition(f"{station}: {column} is not {expected} on every row")
    text = table["VALUE"].str.strip()
    units = table["UNITS"].str.strip()
    bad_units = (units != "AF") & ~(units.isin(["", "---"]) & text.map(is_missing_text))
    if bad_units.any():
        raise StopCondition(f"{station}: {int(bad_units.sum())} rows with unexpected UNITS")
    day = pd.to_datetime(table["DATE TIME"], format=DATE_FORMAT).dt.normalize()
    frame = pd.DataFrame(
        {
            "value": [parse_value(t, station, d) for t, d in zip(text, day)],
            "text": text.to_numpy(),
            "flag": table["DATA_FLAG"].str.strip().to_numpy(),
        },
        index=pd.DatetimeIndex(day.to_numpy()),
    )
    duplicated = frame.index.duplicated(keep=False)
    if duplicated.any():
        distinct = frame[duplicated].groupby(level=0)["value"].nunique(dropna=False)
        if (distinct > 1).any():
            first = distinct[distinct > 1].index[0]
            raise StopCondition(f"{station}: duplicate day labels with differing values, first {first:%Y-%m-%d}")
    info = {
        "rows": int(len(frame)),
        "missing_value_rows": int(frame["value"].isna().sum()),
        "duplicate_rows_collapsed": int(frame.index.duplicated().sum()),
        "rows_before_1990": int((frame.index < FIRST_DAY).sum()),
        "data_flags": {k or "blank": int(v) for k, v in sorted(frame["flag"].value_counts().items())},
    }
    frame = frame[~frame.index.duplicated()]
    info["days_without_row"] = int(len(DAYS.difference(frame.index)))
    frame = frame.reindex(DAYS)
    frame[["text", "flag"]] = frame[["text", "flag"]].fillna("")
    return frame, info


def spike_mask(values, spread):
    x = np.asarray(values, dtype="float64")
    out = np.zeros(x.size, dtype=bool)
    threshold = SPIKE_FRACTION * spread
    for length in (1, 2):
        if x.size < length + 2:
            continue
        a = x[: -(length + 1)]
        b = x[length + 1 :]
        run = np.stack([x[1 + k : x.size - length + k] for k in range(length)])
        diffs = np.concatenate([run - a, run - b])
        one_sign = (diffs > 0).all(axis=0) | (diffs < 0).all(axis=0)
        far = (np.abs(diffs) > threshold).all(axis=0)
        close = np.abs(a - b) <= SPIKE_AB_FRACTION * spread
        for start in np.flatnonzero(one_sign & far & close) + 1:
            out[start : start + length] = True
    return out


def clean_series(raw):
    values = raw.astype("float64").copy()
    step = pd.Series("", index=raw.index, dtype=object)

    def drop(mask, label):
        step[mask] = label
        values[mask] = np.nan

    counts = {
        "cln2_minus9999": int((values == -9999).sum()),
        "cln2_other_negative": int(((values < 0) & (values != -9999)).sum()),
        "cln2_zero": int((values == 0).sum()),
    }
    drop(values <= 0, "CLN2")
    valid = values.dropna()
    if valid.empty:
        raise StopCondition(f"{raw.name}: no positive value")
    window = valid[(valid.index >= M_WINDOW[0]) & (valid.index <= M_WINDOW[1])]
    fallback = len(window) < M_MIN_COUNT
    median = float(valid.median() if fallback else window.median())
    upper = float(valid.quantile(P_QUANTILE))
    low = values < LOW_FRACTION * median
    counts["cln3"] = int(low.sum())
    drop(low, "CLN3")
    high = values > HIGH_FACTOR * upper
    counts["cln4"] = int(high.sum())
    drop(high, "CLN4")
    valid = values.dropna()
    spread = float(valid.quantile(R_QUANTILES[1]) - valid.quantile(R_QUANTILES[0]))
    counts["cln5"] = 0
    passes = 0
    for _ in range(SPIKE_MAX_PASSES):
        valid = values.dropna()
        spikes = spike_mask(valid.to_numpy(), spread)
        if not spikes.any():
            break
        passes += 1
        dates = valid.index[spikes]
        counts["cln5"] += len(dates)
        drop(values.index.isin(dates), "CLN5")
    stats = {"M": median, "M_fallback_all_values": fallback, "P": upper, "R": spread, "cln5_passes": passes}
    return values, step, counts, stats


def short_gaps(series, max_gap):
    missing = series.isna()
    group = (~missing).cumsum()
    size = missing.astype("int64").groupby(group).transform("sum")
    return missing & series.ffill().notna() & series.bfill().notna() & (size <= max_gap)


def forward_fill(series, max_gap=FILL_DAYS):
    fill = short_gaps(series, max_gap)
    return series.where(~fill, series.ffill()), fill


def linear_fill(series, max_gap=FILL_DAYS):
    fill = short_gaps(series, max_gap)
    return series.where(~fill, series.interpolate(method="linear", limit_area="inside"))


def true_runs(mask):
    flags = np.asarray(mask, dtype=bool)
    edges = np.diff(np.concatenate([[0], flags.astype("int8"), [0]]))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1))


def removed_rows(station, frame, cleaned, step):
    valid = cleaned.dropna()
    rows = []
    for day in step.index[step != ""]:
        position = valid.index.searchsorted(day)
        before = valid.index[position - 1] if position > 0 else None
        after = valid.index[position] if position < len(valid) else None
        rows.append(
            {
                "station": station,
                "date": f"{day:%Y-%m-%d}",
                "raw_value": frame.at[day, "text"],
                "step": step[day],
                "previous_valid_date": "" if before is None else f"{before:%Y-%m-%d}",
                "previous_valid_value": np.nan if before is None else valid[before],
                "next_valid_date": "" if after is None else f"{after:%Y-%m-%d}",
                "next_valid_value": np.nan if after is None else valid[after],
                "data_flag": frame.at[day, "flag"],
            }
        )
    return rows


def low_run_rows(station, raw, step, median):
    rows = []
    for first, last in true_runs(step == "CLN3"):
        length = int(last - first + 1)
        if length < LOW_RUN_MIN_DAYS:
            continue
        part = raw.iloc[first : last + 1]
        rows.append(
            {
                "station": station,
                "start": f"{raw.index[first]:%Y-%m-%d}",
                "end": f"{raw.index[last]:%Y-%m-%d}",
                "days": length,
                "min_raw": part.min(),
                "max_raw": part.max(),
                "M": median,
                "threshold": LOW_FRACTION * median,
            }
        )
    return rows


def annual_max_rows(station, cleaned):
    rows = []
    for year in ALL_YEARS:
        part = cleaned[cleaned.index.year == year].dropna()
        rows.append(
            {
                "station": station,
                "year": year,
                "max_af": part.max() if len(part) else np.nan,
                "max_date": f"{part.idxmax():%Y-%m-%d}" if len(part) else "",
                "valid_days": int(len(part)),
            }
        )
    largest = np.nanmax([r["max_af"] for r in rows])
    for row in rows:
        row["ratio_to_station_max"] = row["max_af"] / largest
    return rows


def completeness_row(station, series, stage):
    valid = series.dropna()
    row = {"station": station, "stage": stage, "first_valid": "", "last_valid": "", "longest_internal_gap_days": np.nan}
    if len(valid):
        inner = series.loc[valid.index[0] : valid.index[-1]]
        gaps = [last - first + 1 for first, last in true_runs(inner.isna())]
        row["first_valid"] = f"{valid.index[0]:%Y-%m-%d}"
        row["last_valid"] = f"{valid.index[-1]:%Y-%m-%d}"
        row["longest_internal_gap_days"] = int(max(gaps, default=0))
    share = series.notna().groupby(series.index.year).mean()
    for year in ALL_YEARS:
        row[f"share_{year}"] = round(float(share.get(year, 0.0)), 6)
    return row


def yearly_share(frame, members, years=ALL_YEARS):
    if not members:
        return {year: 0.0 for year in years}
    complete = frame[list(members)].notna().all(axis=1)
    share = complete.groupby(complete.index.year).mean()
    return {year: float(share.get(year, 0.0)) for year in years}


def passes_years(share, years):
    return all(share.get(year, 0.0) >= COMPLETE_SHARE for year in years)


def choose_baseline(share):
    default = range(BASELINE_DEFAULT[0], BASELINE_DEFAULT[1] + 1)
    if passes_years(share, default):
        return BASELINE_DEFAULT, "default_1991_2020"
    best = None
    start = None
    years = sorted(y for y in share if y <= BASELINE_LAST_YEAR)
    for year in years:
        if share[year] < COMPLETE_SHARE:
            start = None
            continue
        if start is None:
            start = year
        length = year - start + 1
        if length >= BASELINE_MIN_YEARS and (best is None or length >= best[1] - best[0] + 1):
            best = (start, year)
    if best is None:
        return None, "none"
    return best, "longest_run"


def admit(valid_frame, in_mask, stations=PANEL):
    main = []
    dropped = []
    for station in stations:
        reasons = []
        if not in_mask[station]:
            reasons.append("outside mask")
        share = yearly_share(valid_frame, [station], ADMISSION_YEARS)
        short = [year for year in ADMISSION_YEARS if share[year] < COMPLETE_SHARE]
        if short:
            reasons.append(f"below {COMPLETE_SHARE:.0%} valid days in {short}")
        if reasons:
            dropped.append({"station": station, "reasons": reasons})
        else:
            main.append(station)
    failing = [d for d in dropped if d["station"] in GROUP_A]
    if failing:
        raise StopCondition(f"group A station fails admission: {failing}")
    return main, dropped


def total_of(frame, members):
    if not members:
        return pd.Series(np.nan, index=frame.index)
    return frame[list(members)].sum(axis=1, min_count=len(members))


def total_members(main, in_mask):
    group_a = [s for s in GROUP_A if in_mask[s]]
    return {
        "total_af": list(main),
        "total_af_plusSNL": list(main) + [SNL],
        "total_af_linear": list(main),
        "total_af_nofill": list(main),
        "total_af_groupA": group_a,
        "total_af_groupA_noBER_ff31": [s for s in group_a if s != "BER"],
        "total_af_noISB_SCC": [s for s in main if s not in ("ISB", "SCC")],
    }


def build_totals(cleaned, filled, fill_flags, members):
    main = members["total_af"]
    linear = pd.DataFrame({s: linear_fill(cleaned[s]) for s in members["total_af_linear"]}, index=cleaned.index)
    ff31 = pd.DataFrame(
        {s: forward_fill(cleaned[s], FILL_DAYS_NOBER)[0] for s in members["total_af_groupA_noBER_ff31"]},
        index=cleaned.index,
    )
    totals = pd.DataFrame(index=cleaned.index)
    totals["total_af"] = total_of(filled, main)
    totals["n_reporting"] = filled[main].notna().sum(axis=1)
    totals["n_selected"] = len(main)
    totals["n_filled"] = fill_flags[main].sum(axis=1).astype("int64")
    totals["total_af_plusSNL"] = total_of(filled, members["total_af_plusSNL"])
    totals["total_af_linear"] = total_of(linear, members["total_af_linear"])
    totals["total_af_nofill"] = total_of(cleaned, members["total_af_nofill"])
    totals["total_af_groupA"] = total_of(filled, members["total_af_groupA"])
    totals["total_af_groupA_noBER_ff31"] = total_of(ff31, members["total_af_groupA_noBER_ff31"])
    totals["total_af_noISB_SCC"] = total_of(filled, members["total_af_noISB_SCC"])
    return totals, ff31


def correlations(first, second, window):
    pair = pd.DataFrame({"a": first, "b": second}).loc[window[0] : window[1]]
    changes = pair - pair.shift(7)
    levels = pair.dropna()
    changes = changes.dropna()
    return {
        "days_levels": int(len(levels)),
        "r_levels": float(levels["a"].corr(levels["b"])) if len(levels) > 1 else None,
        "days_changes": int(len(changes)),
        "r_7day_changes": float(changes["a"].corr(changes["b"])) if len(changes) > 1 else None,
    }


def relative_difference(totals, window=None):
    part = totals if window is None else totals.loc[window[0] : window[1]]
    diff = ((part["total_af_linear"] - part["total_af"]).abs() / part["total_af"]).dropna()
    if diff.empty:
        return {"max": None, "date": None, "days": 0}
    return {"max": float(diff.max()), "date": f"{diff.idxmax():%Y-%m-%d}", "days": int(len(diff))}


def county_and_operator(rest, offset, county_col):
    text = rest.strip()
    if not text:
        return "", ""
    start = offset + len(rest) - len(rest.lstrip())
    if not county_col - 3 <= start <= county_col + 5:
        return "", text
    for county in sorted(CA_COUNTIES + (NO_COUNTY,), key=len, reverse=True):
        if text == county or text.startswith(county + " "):
            return county, text[len(county) :].strip()
    segments = SEGMENT.findall(text)
    return segments[0], " ".join(segments[1:])


def continuation_parts(line, county_col):
    parts = {"name": [], "county": [], "operator": []}
    for match in SEGMENT.finditer(line):
        if match.start() < 10:
            parts["name"].append(match.group())
        elif county_col - 3 <= match.start() <= county_col + 5:
            parts["county"].append(match.group())
        elif match.start() > county_col + 5:
            parts["operator"].append(match.group())
        else:
            parts["name"].append(match.group())
    return parts


def build_record(item):
    match = item["match"]
    county_col = item["county_col"]
    county, operator = county_and_operator(match["rest"], match.start("rest"), county_col)
    pieces = {"name": [], "county": [], "operator": []}
    for line in item["above"]:
        for key, value in continuation_parts(line, county_col).items():
            pieces[key].extend(value)
    pieces["name"].append(match["name"].strip())
    pieces["county"].append(county)
    pieces["operator"].append(operator)
    for line in item["below"]:
        for key, value in continuation_parts(line, county_col).items():
            pieces[key].extend(value)
    joined = {key: " ".join(v for v in value if v) for key, value in pieces.items()}
    return {
        "station_id": match["id"],
        "name": joined["name"],
        "latitude": float(match["lat"]),
        "longitude": float(match["lon"]),
        "elevation_ft": int(match["elev"]),
        "county": joined["county"],
        "operator": joined["operator"],
        "river_basin": item["basin"],
    }


def parse_station_report(text):
    items = []
    problems = []
    basin = ""
    for number, page in enumerate(text.split("\f"), start=1):
        lines = page.split("\n")
        header = next((i for i, line in enumerate(lines) if PAGE_HEADER.match(line)), None)
        preamble = lines if header is None else lines[:header]
        problems.extend(f"page {number}: {line.strip()}" for line in preamble if STATION_LIKE.search(line))
        if header is None:
            continue
        county_col = lines[header].index("COUNTY")
        pending = []
        current = None

        def close(item):
            if item is not None and len(item["below"]) != len(item["above"]):
                problems.append(f"page {number}: uneven wrapped lines around {item['match']['id']}")

        for line in lines[header + 1 :]:
            line = line.rstrip()
            if not line or line.strip() == "(FEET)":
                continue
            match = MAIN_LINE.match(line)
            if match is None and STATION_LIKE.search(line):
                problems.append(f"page {number}: {line.strip()}")
                continue
            if match is None and BASIN_LINE.match(line):
                close(current)
                current = None
                problems.extend(f"page {number}: unassigned line {p.strip()}" for p in pending)
                pending = []
                basin = line.strip()
                continue
            if match is not None:
                close(current)
                current = {"match": match, "above": pending, "below": [], "basin": basin, "county_col": county_col}
                items.append(current)
                pending = []
            elif current is not None and len(current["below"]) < len(current["above"]):
                current["below"].append(line)
            else:
                pending.append(line)
        close(current)
        problems.extend(f"page {number}: unassigned line {p.strip()}" for p in pending)
    frame = pd.DataFrame([build_record(item) for item in items])
    return frame, problems


def fix_coordinates(stations):
    stations = stations.copy()
    notes = []
    positive = stations["longitude"] > 0
    notes.extend(f"{s}: positive longitude negated" for s in stations.loc[positive, "station_id"])
    stations.loc[positive, "longitude"] = -stations.loc[positive, "longitude"]
    bad = ~(stations["latitude"].between(*LAT_RANGE) & stations["longitude"].between(*LON_RANGE))
    for row in stations[bad].itertuples():
        notes.append(f"{row.station_id}: coordinates out of range ({row.latitude}, {row.longitude}), left empty")
    stations.loc[bad, ["latitude", "longitude"]] = np.nan
    return stations, notes


def require_panel_rows(stations):
    wanted = PANEL + (SNL,)
    counts = stations["station_id"].value_counts()
    bad = {s: int(counts.get(s, 0)) for s in wanted if counts.get(s, 0) != 1}
    if bad:
        raise StopCondition(f"panel or SNL rows not exactly once: {bad}")
    missing = stations[stations["station_id"].isin(wanted) & stations[["latitude", "longitude"]].isna().any(axis=1)]
    if len(missing):
        raise StopCondition(f"panel or SNL without coordinates: {sorted(missing['station_id'])}")


def station_role(station):
    if station in GROUP_A:
        return "panel_A"
    if station in GROUP_B:
        return "panel_B"
    if station == SNL:
        return "snl_sensitivity"
    if station in SAN_LUIS_DUPLICATES:
        return "san_luis_duplicate"
    return "not_in_panel"


def mask_test(stations, mask):
    mask = mask.to_crs(4326)
    union = mask.geometry.union_all()
    boundary = gpd.GeoSeries([union], crs=4326).to_crs(3310).iloc[0].boundary
    out = stations.copy()
    out["in_mask"] = pd.Series(pd.NA, index=out.index, dtype="boolean")
    out["huc4"] = ""
    out["km_to_mask_boundary"] = np.nan
    have = out[["latitude", "longitude"]].notna().all(axis=1)
    points = [Point(xy) for xy in zip(out.loc[have, "longitude"], out.loc[have, "latitude"])]
    projected = gpd.GeoSeries(points, crs=4326).to_crs(3310)
    for index, point, metric in zip(out.index[have], points, projected):
        inside = bool(union.contains(point))
        km = metric.distance(boundary) / 1000.0
        out.at[index, "in_mask"] = inside
        out.at[index, "km_to_mask_boundary"] = round(-km if inside else km, 3)
        if inside:
            hits = mask[mask.geometry.intersects(point)]
            out.at[index, "huc4"] = str(hits["huc4"].iloc[0])
    return out


def duplicate_pairs(stations):
    panel = stations[stations["station_id"].isin(PANEL)].reset_index(drop=True)
    points = gpd.GeoSeries(
        [Point(xy) for xy in zip(panel["longitude"], panel["latitude"])], crs=4326
    ).to_crs(3310)
    pairs = []
    for i in range(len(panel)):
        for j in range(i + 1, len(panel)):
            a, b = panel.iloc[i], panel.iloc[j]
            identical = a["latitude"] == b["latitude"] and a["longitude"] == b["longitude"]
            near = points.iloc[i].distance(points.iloc[j]) <= DUPLICATE_KM * 1000.0
            if identical or (near and a["name"].split()[0] == b["name"].split()[0]):
                pairs.append((a["station_id"], b["station_id"]))
    return pairs


def pdf_text(path):
    if shutil.which("pdftotext") is None:
        raise StopCondition("pdftotext is not installed (sudo apt install poppler-utils)")
    result = subprocess.run(["pdftotext", "-layout", str(path), "-"], capture_output=True, check=True)
    return result.stdout.decode("utf-8")


def with_capacity_columns(table):
    out = table.copy()
    out["approx_capacity_af"] = ""
    out["capacity_source"] = ""
    return out


def station_tables(meta):
    listed = ["station_id", "name", "operator", "latitude", "longitude", "county", "huc4", "role"]
    inside = meta["in_mask"].fillna(False).astype(bool)
    outside = meta["in_mask"].notna() & ~inside
    panel = meta.set_index("station_id").loc[list(PANEL)].reset_index()
    near = meta[outside & (meta["km_to_mask_boundary"] <= NEAR_MASK_KM)]
    return {
        "station_meta": meta,
        "in_mask_not_in_panel": with_capacity_columns(meta[inside & ~meta["station_id"].isin(PANEL)][listed]),
        "panel_capacity": with_capacity_columns(panel[listed]),
        "near_mask": near,
    }


def known_value_checks(raw, cleaned, step):
    real = []
    for station, day in KNOWN_REAL:
        day = pd.Timestamp(day)
        before, after = raw[station][day], cleaned[station][day]
        real.append({"station": station, "date": f"{day:%Y-%m-%d}", "raw": before, "step": step[station][day], "ok": bool(after == before)})
    hth = step["HTH"][step["HTH"].index.year == 1991]
    real.append(
        {
            "station": "HTH",
            "date": "1991",
            "raw": None,
            "step": {k: int(v) for k, v in hth[hth != ""].value_counts().items()},
            "ok": bool((hth != "CLN3").all()),
        }
    )
    errors = []
    for station, day in KNOWN_ERRORS:
        day = pd.Timestamp(day)
        ok = step[station][day] != "" and pd.isna(cleaned[station][day])
        errors.append({"station": station, "date": f"{day:%Y-%m-%d}", "raw": raw[station][day], "step": step[station][day], "ok": bool(ok)})
    glitch = []
    for station in GLITCH_STATIONS:
        window = cleaned[station].loc[GLITCH_WINDOW[0] : GLITCH_WINDOW[1]]
        steps = step[station].loc[GLITCH_WINDOW[0] : GLITCH_WINDOW[1]]
        glitch.append(
            {
                "station": station,
                "surviving": {f"{d:%Y-%m-%d}": float(v) for d, v in window.dropna().items()},
                "removed": {k: int(v) for k, v in steps[steps != ""].value_counts().items()},
                "ok": bool(window.isna().all()),
            }
        )
    return {"A6": real, "A7": errors, "A8": glitch}


LEDGER_ROWS = (
    (
        "2026.12.03",
        "T0",
        "Manual browser download of 29 CDEC daily sensor-15 CSVs (1990-2025) and station reports, because CDEC robots.txt disallows automated access; written permission requested 2026-12-02, no reply as of 2026-12-03.",
        "No grid outcome",
        "Source of the D5 reservoir storage inputs",
    ),
    (
        "2026.12.03",
        "T0",
        "R7 incident: the first ORO file ran to 2026-12-01 (335 rows after the lock date, including summer 2026 reservoir storage); tail rows were seen by Claude during a format check, values not used; file deleted and re-downloaded to 2025-12-31, identical on shared days. To be repeated in the freeze attestation.",
        "No grid outcome (post-lock reservoir storage rows seen, not used)",
        "ORO file replaced; R7 date guard added before any value is read",
    ),
    (
        "2026.12.03",
        "T0",
        "D5 data-quality rules: the group A/B station lists were written before downloading. Applying the baseline rule to group A, the admission rule and the cleaning rules were decided AFTER seeing coverage, error patterns and that all 27 stations satisfy no baseline run. Data-informed on coverage and error patterns only; no outcome data.",
        "None",
        "D5 baseline, admission and cleaning rules",
    ),
    (
        "2026.12.03",
        "T0",
        "SNL downloaded after the panel was fixed and kept as a sensitivity only, for a physical reason (pumped, operations-driven storage).",
        "None",
        "SNL enters total_af_plusSNL only",
    ),
)


def append_ledger(path, rows=LEDGER_ROWS):
    text = Path(path).read_text(encoding="utf-8")
    new = [row for row in rows if f"| {row[2]} |" not in text]
    if not new:
        return 0
    if not text.endswith("\n"):
        text += "\n"
    text += "".join("| " + " | ".join(row) + " |\n" for row in new)
    atomic.write_text(text, path)
    return len(new)


def figure(totals, observed, filled_flags, baseline, path):
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(15, 12), height_ratios=[2, 3], sharex=False)
    for column, label in (("total_af", "main set"), ("total_af_plusSNL", "main set plus SNL"), ("total_af_groupA", "group A")):
        top.plot(totals.index, totals[column] / 1e6, linewidth=0.8, label=label)
    top.axvspan(pd.Timestamp(f"{baseline[0]}-01-01"), pd.Timestamp(f"{baseline[1]}-12-31"), color="0.9", label="baseline")
    top.set_xlim(DAYS[0], DAYS[-1])
    top.set_ylabel("storage (million AF)")
    top.set_title("CDEC storage in a panel of large reservoirs")
    top.legend(loc="upper left", ncol=4, fontsize=8)
    stations = list(observed.columns)
    code = np.zeros((len(stations), len(observed)), dtype="int8")
    for row, station in enumerate(stations):
        code[row, observed[station].notna().to_numpy()] = 2
        code[row, filled_flags[station].to_numpy() == 1] = 1
    colors = ["#c0392b", "#f39c12", "#2e86c1"]
    bottom.imshow(
        np.repeat(code, 40, axis=0),
        aspect="auto",
        cmap=ListedColormap(colors),
        vmin=0,
        vmax=2,
        interpolation="antialiased",
        interpolation_stage="rgba",
        extent=(DAYS[0].year, DAYS[-1].year + 1, len(stations), 0),
    )
    bottom.set_yticks(np.arange(len(stations)) + 0.5, stations, fontsize=7)
    bottom.set_title("Coverage by station and day")
    bottom.legend(
        handles=[Patch(color=c, label=n) for c, n in zip(colors[::-1], ("observed", "filled", "missing"))],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.04),
        ncol=3,
        fontsize=8,
    )
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    fig.savefig(tmp, format="png", dpi=150)
    plt.close(fig)
    os.replace(tmp, path)


def run():
    config.ensure_dirs()
    out = {}
    if shutil.which("pdftotext") is None:
        raise StopCondition("pdftotext is not installed (sudo apt install poppler-utils)")

    paths = check_file_set(RAW_DIR)
    entries = manifest_entries(RAW_DIR)
    write_manifest(entries, MANIFEST_PATH)
    for path in paths:
        check_header(path)
    out["obs_date_2026_01_01"] = date_guard(paths)
    frames, infos = {}, {}
    for station, path in zip(FILE_IDS, paths):
        frames[station], infos[station] = load_station(path, station)
    out["input_sha256"] = {e["path"]: e["sha256"] for e in entries}

    stations, problems = parse_station_report(pdf_text(REPORT_PDF))
    stations, notes = fix_coordinates(stations)
    out["report_rows_parsed"] = int(len(stations))
    out["report_parse_problems"] = problems
    out["report_coordinate_notes"] = notes
    known = set(CA_COUNTIES) | {NO_COUNTY}
    out["report_unknown_counties"] = sorted(
        f"{r.station_id}: {r.county!r}" for r in stations.itertuples() if r.county and r.county not in known
    )
    require_panel_rows(stations)
    meta = mask_test(stations, gpd.read_file(MASK_PATH))
    meta["role"] = meta["station_id"].map(station_role)
    out["meta"] = meta
    for name, table in station_tables(meta).items():
        atomic.write_csv(table, TABLES[name], index=False)
    pairs = duplicate_pairs(meta)
    if pairs:
        raise StopCondition(f"possible duplicate panel stations: {pairs}")
    in_mask = {s: bool(meta.loc[meta["station_id"] == s, "in_mask"].iloc[0]) for s in PANEL + (SNL,)}
    out["in_mask"] = in_mask

    raw, cleaned, step, filled, fill_flags = {}, {}, {}, {}, {}
    removed, low_runs, counts_rows, annual, completeness = [], [], [], [], []
    for station in FILE_IDS:
        raw[station] = frames[station]["value"].rename(station)
        cleaned[station], step[station], counts, stats = clean_series(raw[station])
        filled[station], fill_flags[station] = forward_fill(cleaned[station])
        info = infos[station]
        removed.extend(removed_rows(station, frames[station], cleaned[station], step[station]))
        low_runs.extend(low_run_rows(station, raw[station], step[station], stats["M"]))
        annual.extend(annual_max_rows(station, cleaned[station]))
        completeness.append(completeness_row(station, cleaned[station], "before_fill"))
        completeness.append(completeness_row(station, filled[station], "after_fill"))
        counts_rows.append(
            {
                "station": station,
                "rows": info["rows"],
                "days_without_row": info["days_without_row"],
                "rows_before_1990": info["rows_before_1990"],
                "duplicate_rows_collapsed": info["duplicate_rows_collapsed"],
                "cln1_missing_rows": info["missing_value_rows"],
                **counts,
                "removed_total": int((step[station] != "").sum()),
                "cln6_filled_days": int(fill_flags[station].sum()),
                "valid_observed_days": int(cleaned[station].notna().sum()),
                **stats,
                "data_flags": ";".join(f"{k}:{v}" for k, v in info["data_flags"].items()),
                "obs_date_2026_01_01_rows": out["obs_date_2026_01_01"][station],
            }
        )
    removed_columns = [
        "station", "date", "raw_value", "step", "previous_valid_date", "previous_valid_value",
        "next_valid_date", "next_valid_value", "data_flag",
    ]
    low_columns = ["station", "start", "end", "days", "min_raw", "max_raw", "M", "threshold"]
    audit = {
        "removed": pd.DataFrame(removed, columns=removed_columns),
        "low_runs": pd.DataFrame(low_runs, columns=low_columns),
        "cleaning_counts": pd.DataFrame(counts_rows),
        "annual_max": pd.DataFrame(annual),
        "completeness": pd.DataFrame(completeness),
    }
    for name, table in audit.items():
        atomic.write_csv(table, TABLES[name], index=False)
    out.update(audit)

    checks = known_value_checks(raw, cleaned, step)
    out["known_checks"] = checks
    failed = {key: [c for c in value if not c["ok"]] for key, value in checks.items()}
    failed = {key: value for key, value in failed.items() if value}
    if failed:
        raise StopCondition(f"known-value checks failed: {failed}")

    cleaned = pd.DataFrame(cleaned, index=DAYS)
    filled = pd.DataFrame(filled, index=DAYS)
    fill_flags = pd.DataFrame(fill_flags, index=DAYS).astype("int8")

    group_a = [s for s in GROUP_A if in_mask[s]]
    share_a = yearly_share(filled, group_a)
    out["C_group_a"] = share_a
    baseline, branch = choose_baseline(share_a) if group_a else (None, "none")
    if baseline != BASELINE_EXPECTED:
        table = {year: round(value, 4) for year, value in share_a.items()}
        raise StopCondition(f"baseline {baseline} ({branch}) differs from {BASELINE_EXPECTED}; C(y) = {table}")
    main, dropped = admit(filled, in_mask)
    share_main = yearly_share(filled, main)
    out["C_main"] = share_main
    if not passes_years(share_main, ADMISSION_YEARS):
        raise StopCondition(f"joint check fails: C(y) of the main set = {share_main}")

    members = total_members(main, in_mask)
    totals, ff31 = build_totals(cleaned, filled, fill_flags, members)
    share_nober = yearly_share(ff31, members["total_af_groupA_noBER_ff31"])
    out["C_groupA_noBER_ff31"] = share_nober

    findings = []
    snl_share = yearly_share(filled, [SNL], ADMISSION_YEARS)
    usable = {name: True for name in members}
    usable["total_af_plusSNL"] = in_mask[SNL] and passes_years(snl_share, ADMISSION_YEARS)
    usable["total_af_groupA_noBER_ff31"] = passes_years(share_nober, range(BASELINE_DEFAULT[0], BASELINE_DEFAULT[1] + 1))
    if not usable["total_af_plusSNL"]:
        short = [y for y in ADMISSION_YEARS if snl_share[y] < COMPLETE_SHARE]
        findings.append(f"total_af_plusSNL unusable: SNL in mask {in_mask[SNL]}, short years {short}")
    if not usable["total_af_groupA_noBER_ff31"]:
        short = [y for y in range(1991, 2021) if share_nober[y] < COMPLETE_SHARE]
        findings.append(f"total_af_groupA_noBER_ff31 unusable: C(y) below {COMPLETE_SHARE} in {short}")
    out["usable"] = usable
    out["main_set"] = main
    out["dropped"] = dropped
    out["members"] = members
    out["baseline"] = {"start": baseline[0], "end": baseline[1], "branch": branch}
    out["findings"] = findings

    sensitivities = [c for c in members if c != "total_af"]
    out["vs_sensitivity"] = {c: correlations(totals["total_af"], totals[c], ANALYSIS_WINDOW) for c in sensitivities}
    swv = correlations(totals["total_af"], filled[SWV], SWV_WINDOW)
    ratio = (totals["total_af"] / filled[SWV]).loc[SWV_WINDOW[0] : SWV_WINDOW[1]].dropna()
    swv["median_ratio"] = float(ratio.median()) if len(ratio) else None
    out["vs_swv"] = swv
    out["linear_max_relative_difference"] = {
        "all_days": relative_difference(totals),
        "2001_2025": relative_difference(totals, ANALYSIS_WINDOW),
    }
    counts_table = audit["cleaning_counts"].set_index("station")
    out["removed_vs_exploratory"] = {
        s: {"removed": int(counts_table.at[s, "removed_total"]), "exploratory": EXPLORATORY_REMOVED.get(s, "0 to 12")}
        for s in FILE_IDS
    }
    listed = station_tables(meta)["in_mask_not_in_panel"]
    out["in_mask_not_in_panel_count"] = int(len(listed))

    previous = {p.name: sha256_of(p) for p in PROCESSED_CSVS if p.exists()}
    index_label = "date"
    atomic.write_csv(filled[list(PRODUCT_IDS)], DAILY_PATH, index_label=index_label, float_format="%.10g")
    atomic.write_csv(fill_flags[list(PRODUCT_IDS)], FILLED_PATH, index_label=index_label)
    atomic.write_csv(totals, TOTAL_PATH, index_label=index_label, float_format="%.10g")
    current = {p.name: sha256_of(p) for p in PROCESSED_CSVS}
    out["processed_sha256"] = current
    out["identical_to_previous"] = None if len(previous) < len(current) else previous == current

    record = {
        "baseline": out["baseline"],
        "baseline_total_af_groupA_noBER_ff31": {"start": BASELINE_DEFAULT[0], "end": BASELINE_DEFAULT[1]},
        "members": members,
        "dropped": dropped,
        "usable": usable,
        "C_group_a": share_a,
        "C_main": share_main,
        "C_groupA_noBER_ff31": share_nober,
        "thresholds": {
            "M_window": [f"{d:%Y-%m-%d}" for d in M_WINDOW],
            "M_min_count": M_MIN_COUNT,
            "P_quantile": P_QUANTILE,
            "R_quantiles": list(R_QUANTILES),
            "low_fraction_of_M": LOW_FRACTION,
            "high_factor_of_P": HIGH_FACTOR,
            "spike_fraction_of_R": SPIKE_FRACTION,
            "spike_neighbour_fraction_of_R": SPIKE_AB_FRACTION,
            "spike_max_passes": SPIKE_MAX_PASSES,
            "fill_days": FILL_DAYS,
            "fill_days_groupA_noBER": FILL_DAYS_NOBER,
            "complete_share": COMPLETE_SHARE,
            "baseline_min_years": BASELINE_MIN_YEARS,
        },
        "input_sha256": out["input_sha256"],
    }
    atomic.write_text(json.dumps(record, indent=2) + "\n", BASELINE_PATH)
    figure(totals, cleaned[list(PRODUCT_IDS)], fill_flags[list(PRODUCT_IDS)], baseline, FIGURE_PATH)
    out["ledger_rows_added"] = append_ledger(LEDGER_PATH)
    out["raw_unchanged"] = manifest_entries(RAW_DIR) == entries
    return out
