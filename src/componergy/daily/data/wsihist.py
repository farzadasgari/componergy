import html as html_lib
import re

import numpy as np
import pandas as pd

from componergy.daily import config
from componergy.daily.data import atomic, fetch

URL = "https://cdec.water.ca.gov/reportapp/javareports?name=WSIHIST"
RAW_PATH = config.DATA_RAW / "dwr" / "wsihist.html"
PRIMARY_PATH = config.DATA_PROCESSED / "wsihist_primary.csv"
SECONDARY_PATH = config.DATA_PROCESSED / "wsihist_secondary.csv"

YEAR_TYPES = {"W", "AN", "BN", "D", "C"}
ROW_PATTERN = re.compile(r"^\s*(\d{4})(\s|$)")
PRIMARY_COLUMNS = [
    "wy",
    "sac_oct_mar",
    "sac_apr_jul",
    "sac_wysum",
    "sac_index",
    "sac_type",
    "sj_oct_mar",
    "sj_apr_jul",
    "sj_wysum",
    "sj_index",
    "sj_type",
]
SECONDARY_COLUMNS = ["wy", "sac_index", "sac_type", "sj_index", "sj_type"]


class WsihistParseError(Exception):
    pass


def fetch_wsihist(force=False):
    return fetch.fetch_and_record(URL, RAW_PATH, force=force)


def _preformatted_lines(html):
    match = re.search(r"<pre[^>]*>(.*?)</pre>", html, re.S | re.I)
    if match is None:
        raise WsihistParseError("no preformatted block found")
    text = html_lib.unescape(match.group(1)).replace("\r", "")
    return text.split("\n")


def _section_rows(lines, header_test):
    header_at = next((i for i, ln in enumerate(lines) if header_test(ln)), None)
    if header_at is None:
        raise WsihistParseError("section header not found")
    header = lines[header_at]
    cut = header.index("Yr-type") + len("Yr-type")
    rows = []
    for ln in lines[header_at + 1 :]:
        if ROW_PATTERN.match(ln):
            rows.append(ln)
        elif rows and ln.strip():
            break
        elif rows and not ln.strip():
            break
    return rows, cut


def _split_row(ln, cut, width):
    tokens = [(m.start(), m.group()) for m in re.finditer(r"\S+", ln)]
    wy = tokens[0][1]
    left = [t for s, t in tokens[1:] if s < cut]
    right = [t for s, t in tokens[1:] if s >= cut]
    for side in (left, right):
        if len(side) not in (0, width):
            raise WsihistParseError(f"unexpected token count in row: {ln!r}")
    left = left or [None] * width
    right = right or [None] * width
    return wy, left, right


def _typed(df, type_columns):
    for col in df.columns:
        if col in type_columns:
            bad = set(df[col].dropna()) - YEAR_TYPES
            if bad:
                raise WsihistParseError(f"unknown year types in {col}: {sorted(bad)}")
        elif col == "wy":
            df[col] = df[col].astype(int)
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    return df


def parse_primary(html):
    lines = _preformatted_lines(html)
    rows, cut = _section_rows(
        lines, lambda ln: "Oct-Mar" in ln and "Yr-type" in ln and ln.lstrip().startswith("WY")
    )
    records = []
    for ln in rows:
        wy, left, right = _split_row(ln, cut, 5)
        records.append([wy] + left + right)
    if not records:
        raise WsihistParseError("no rows in primary table")
    df = pd.DataFrame(records, columns=PRIMARY_COLUMNS).replace({None: np.nan})
    df = _typed(df, {"sac_type", "sj_type"})
    return df.sort_values("wy").reset_index(drop=True)


def parse_secondary(html):
    lines = _preformatted_lines(html)
    try:
        rows, cut = _section_rows(
            lines,
            lambda ln: "Yr-type" in ln and "Oct-Mar" not in ln and ln.lstrip().startswith("WY"),
        )
    except WsihistParseError:
        return None
    records = []
    for ln in rows:
        wy, left, right = _split_row(ln, cut, 2)
        records.append([wy] + left + right)
    if not records:
        return None
    df = pd.DataFrame(records, columns=SECONDARY_COLUMNS).replace({None: np.nan})
    df = _typed(df, {"sac_type", "sj_type"})
    return df.sort_values("wy").reset_index(drop=True)


def compare_tables(primary, secondary, start=2000, end=2025):
    merged = primary.merge(secondary, on="wy", suffixes=("_p", "_s"))
    merged = merged[(merged["wy"] >= start) & (merged["wy"] <= end)]
    return {
        "years": len(merged),
        "max_abs_sac_index_diff": float((merged["sac_index_p"] - merged["sac_index_s"]).abs().max()),
        "sac_type_mismatches": int((merged["sac_type_p"] != merged["sac_type_s"]).sum()),
        "sj_type_mismatches": int((merged["sj_type_p"] != merged["sj_type_s"]).sum()),
    }


def run(force=False):
    entry = fetch_wsihist(force=force)
    print(f"[wsihist] {entry['destination']} {entry['bytes']} bytes skipped={entry['skipped']}")
    with open(RAW_PATH, encoding="utf-8", errors="replace") as handle:
        html = handle.read()
    primary = parse_primary(html)
    atomic.write_csv(primary, PRIMARY_PATH, index=False)
    print(f"[wsihist] primary first wy: {primary['wy'].min()}, last wy: {primary['wy'].max()}")
    print(f"[wsihist] primary rows: {len(primary)}")
    print(primary[(primary["wy"] >= 2015) & (primary["wy"] <= 2025)].tail(11).to_string(index=False))
    secondary = parse_secondary(html)
    if secondary is None:
        print("[wsihist] secondary table could not be separated cleanly; skipped")
        return primary, None
    atomic.write_csv(secondary, SECONDARY_PATH, index=False)
    print(
        f"[wsihist] secondary rows: {len(secondary)}, "
        f"wy {secondary['wy'].min()} to {secondary['wy'].max()}"
    )
    comparison = compare_tables(primary, secondary)
    print(
        f"[wsihist] 2000-2025 ({comparison['years']} years): "
        f"max |Sacramento index difference| = {comparison['max_abs_sac_index_diff']:.2f}, "
        f"Sacramento year-type mismatches = {comparison['sac_type_mismatches']}, "
        f"San Joaquin year-type mismatches = {comparison['sj_type_mismatches']}"
    )
    return primary, secondary
