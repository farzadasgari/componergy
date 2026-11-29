import pandas as pd

from componergy.daily import config
from componergy.daily.data import atomic, fetch

URL = "https://www.eia.gov/dnav/ng/hist_xls/RNGWHHDd.xls"
RAW_PATH = config.DATA_RAW / "eia_gas" / "RNGWHHDd.xls"
OUT_PATH = config.DATA_PROCESSED / "henry_hub_daily.csv"
SHEET = "Data 1"
GAP_DAYS = 4


def fetch_gasprice(force=False):
    return fetch.fetch_and_record(URL, RAW_PATH, force=force)


def read_raw(path=None):
    path = RAW_PATH if path is None else path
    return pd.read_excel(path, sheet_name=SHEET, header=None)


def clean(df):
    out = df.iloc[:, :2].copy()
    out.columns = ["date", "price_usd_mmbtu"]
    out["date"] = pd.to_datetime(out["date"], errors="coerce", format="mixed")
    out["price_usd_mmbtu"] = pd.to_numeric(out["price_usd_mmbtu"], errors="coerce")
    out = out.dropna(subset=["date"])
    out = out.sort_values("date").drop_duplicates("date", keep="last")
    return out.reset_index(drop=True)


def summarize(df):
    gaps = df["date"].diff().dt.days
    return {
        "first_date": df["date"].min().date().isoformat(),
        "last_date": df["date"].max().date().isoformat(),
        "rows": len(df),
        "missing_values": int(df["price_usd_mmbtu"].isna().sum()),
        "gaps_over_4_days": int((gaps > GAP_DAYS).sum()),
    }


def run(force=False):
    entry = fetch_gasprice(force=force)
    print(f"[gasprice] {entry['destination']} {entry['bytes']} bytes skipped={entry['skipped']}")
    df = clean(read_raw())
    atomic.write_csv(df, OUT_PATH, index=False, date_format="%Y-%m-%d")
    summary = summarize(df)
    print(f"[gasprice] first date: {summary['first_date']}")
    print(f"[gasprice] last date: {summary['last_date']}")
    print(f"[gasprice] rows: {summary['rows']}")
    print(f"[gasprice] missing values: {summary['missing_values']}")
    print(f"[gasprice] gaps longer than {GAP_DAYS} calendar days: {summary['gaps_over_4_days']}")
    return summary
