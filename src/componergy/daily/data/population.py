import pandas as pd

from componergy.daily import config
from componergy.daily.data import fetch

URL = "https://www2.census.gov/geo/docs/reference/cenpop2020/blkgrp/CenPop2020_Mean_BG06.txt"
RAW_PATH = config.DATA_RAW / "census" / "CenPop2020_Mean_BG06.txt"

CODE_COLUMNS = ["STATEFP", "COUNTYFP", "TRACTCE", "BLKGRPCE"]
COLUMNS = CODE_COLUMNS + ["POPULATION", "LATITUDE", "LONGITUDE"]


class PopulationCheckError(Exception):
    pass


def fetch_population(force=False):
    return fetch.fetch_and_record(URL, RAW_PATH, force=force)


def load_ca_block_groups(path=None):
    path = RAW_PATH if path is None else path
    df = pd.read_csv(path, encoding="utf-8-sig", dtype={c: str for c in CODE_COLUMNS})
    df.columns = [str(c).strip() for c in df.columns]
    df = df[COLUMNS].copy()
    df["POPULATION"] = pd.to_numeric(df["POPULATION"]).astype(int)
    df["LATITUDE"] = pd.to_numeric(df["LATITUDE"], errors="coerce").astype(float)
    df["LONGITUDE"] = pd.to_numeric(df["LONGITUDE"], errors="coerce").astype(float)
    return df


def check_block_groups(df):
    missing = df["LATITUDE"].isna() | df["LONGITUDE"].isna()
    zero = df["POPULATION"] == 0
    summary = {
        "rows": len(df),
        "total_population": int(df["POPULATION"].sum()),
        "zero_population_rows": int(zero.sum()),
        "missing_coordinate_rows": int(missing.sum()),
        "missing_coordinate_nonzero_population_rows": int((missing & ~zero).sum()),
    }
    if summary["missing_coordinate_nonzero_population_rows"]:
        raise PopulationCheckError(
            f"{summary['missing_coordinate_nonzero_population_rows']} rows with missing "
            "coordinates have POPULATION != 0"
        )
    return summary


def run(force=False):
    entry = fetch_population(force=force)
    print(f"[population] {entry['destination']} {entry['bytes']} bytes skipped={entry['skipped']}")
    df = load_ca_block_groups()
    try:
        summary = check_block_groups(df)
    except PopulationCheckError as exc:
        print(f"[population] STOP: {exc}")
        raise
    print(f"[population] rows: {summary['rows']}")
    print(f"[population] total population: {summary['total_population']:,}")
    print(f"[population] rows with POPULATION == 0: {summary['zero_population_rows']}")
    print(f"[population] rows with missing coordinates: {summary['missing_coordinate_rows']}")
    print("[population] every missing-coordinate row has POPULATION == 0: True")
    return summary
