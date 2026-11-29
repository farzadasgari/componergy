import zipfile
from pathlib import Path

import openpyxl
import pandas as pd

from componergy.daily import config
from componergy.daily.data import atomic, fetch

URL = "https://www.eia.gov/electricity/data/eia860/xls/eia8602025.zip"
RAW_PATH = config.DATA_RAW / "eia860" / "eia8602025.zip"
EXTRACT_DIR = config.DATA_INTERMEDIATE / "eia860_2025"
OUT_PATH = config.DATA_PROCESSED / "eia860_ca_generators.csv"
GENERATOR_WORKBOOK = "3_1_Generator_Y2025.xlsx"
SHEETS = [("Operable", "operable"), ("Retired and Canceled", "retired_and_canceled")]
HEADER_NEEDLE = "Plant Code"
MAX_HEADER_SCAN = 100

COLUMN_CANDIDATES = {
    "plant_code": ["Plant Code"],
    "generator_id": ["Generator ID"],
    "technology": ["Technology"],
    "prime_mover": ["Prime Mover"],
    "energy_source_1": ["Energy Source 1"],
    "nameplate_mw": ["Nameplate Capacity (MW)"],
    "summer_mw": ["Summer Capacity (MW)"],
    "winter_mw": ["Winter Capacity (MW)"],
    "operating_month": ["Operating Month"],
    "operating_year": ["Operating Year"],
    "retirement_month": ["Retirement Month"],
    "retirement_year": ["Retirement Year"],
    "status": ["Status"],
}
OUTPUT_COLUMNS = list(COLUMN_CANDIDATES) + ["source_sheet"]


class HeaderNotFoundError(Exception):
    pass


def fetch_eia860(force=False):
    return fetch.fetch_and_record(URL, RAW_PATH, force=force)


def extract_zip(zip_path=None, destination=None):
    zip_path = RAW_PATH if zip_path is None else zip_path
    destination = EXTRACT_DIR if destination is None else Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    with zipfile.ZipFile(zip_path) as archive:
        names = archive.namelist()
        for name in names:
            target = (destination / name).resolve()
            if root != target and root not in target.parents:
                raise ValueError(f"unsafe path in archive: {name}")
        archive.extractall(destination)
    return names


def sheet_names(path):
    workbook = openpyxl.load_workbook(path, read_only=True)
    try:
        return list(workbook.sheetnames)
    finally:
        workbook.close()


def find_header_row(path, sheet, needle=HEADER_NEEDLE, max_rows=MAX_HEADER_SCAN):
    workbook = openpyxl.load_workbook(path, read_only=True)
    try:
        worksheet = workbook[sheet]
        for index, row in enumerate(worksheet.iter_rows(values_only=True)):
            if index >= max_rows:
                break
            if any(isinstance(cell, str) and needle in cell for cell in row):
                return index
    finally:
        workbook.close()
    raise HeaderNotFoundError(f"no row containing {needle!r} in first {max_rows} rows of {sheet}")


def read_sheet(path, sheet):
    header_row = find_header_row(path, sheet)
    df = pd.read_excel(path, sheet_name=sheet, header=header_row)
    df.columns = [str(c).strip() for c in df.columns]
    return df, header_row


def _clean_value(series):
    if series.dtype == object or str(series.dtype).startswith("string"):
        series = series.astype("string").str.strip().replace("", pd.NA)
    return series


def standardize(df, source_sheet):
    out = pd.DataFrame(index=df.index)
    used = {}
    for target, candidates in COLUMN_CANDIDATES.items():
        found = next((c for c in candidates if c in df.columns), None)
        used[target] = found
        out[target] = _clean_value(df[found]) if found else pd.NA
    out["source_sheet"] = source_sheet
    return out, used


def build_ca_generators(workbook_path=None):
    workbook_path = EXTRACT_DIR / GENERATOR_WORKBOOK if workbook_path is None else workbook_path
    frames = []
    columns_used = {}
    for sheet, label in SHEETS:
        df, header_row = read_sheet(workbook_path, sheet)
        ca = df[df["State"].astype("string").str.strip() == "CA"]
        standardized, used = standardize(ca, label)
        columns_used[sheet] = {"header_row_index": header_row, "columns": used}
        frames.append(standardized)
    result = pd.concat(frames, ignore_index=True)[OUTPUT_COLUMNS]
    for col in ("nameplate_mw", "summer_mw", "winter_mw"):
        result[col] = pd.to_numeric(result[col], errors="coerce")
    for col in ("plant_code", "operating_month", "operating_year", "retirement_month", "retirement_year"):
        result[col] = pd.to_numeric(result[col], errors="coerce").astype("Int64")
    atomic.write_csv(result, OUT_PATH, index=False)
    return result, columns_used


def run(force=False):
    entry = fetch_eia860(force=force)
    print(f"[eia860] {entry['destination']} {entry['bytes']} bytes skipped={entry['skipped']}")
    names = extract_zip()
    print("[eia860] files in zip:")
    for name in names:
        print(f"[eia860]   {name}")
    for name in names:
        if name.lower().endswith(".xlsx"):
            print(f"[eia860] sheets in {name}: {sheet_names(EXTRACT_DIR / name)}")
    result, columns_used = build_ca_generators()
    for sheet, info in columns_used.items():
        print(f"[eia860] {sheet}: header row index {info['header_row_index']}")
        for target, found in info["columns"].items():
            print(f"[eia860]   {target} <- {found if found else '(missing, left empty)'}")
    print(f"[eia860] CA rows: {len(result)} ({result['source_sheet'].value_counts().to_dict()})")
    print("[eia860] Technology counts (CA):")
    print(result["technology"].value_counts(dropna=False).to_string())
    print("[eia860] Prime Mover counts (CA):")
    print(result["prime_mover"].value_counts(dropna=False).to_string())
    operable = result[result["source_sheet"] == "operable"]
    print("[eia860] total nameplate MW by Technology (CA, Operable sheet):")
    print(operable.groupby("technology")["nameplate_mw"].sum().sort_values(ascending=False).round(1).to_string())
    return result
