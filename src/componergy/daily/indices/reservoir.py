import json

import numpy as np
import pandas as pd

from componergy.daily import config
from componergy.daily.indices import aggregate

LOCK_DATE = pd.Timestamp(config.BASELINE_END_YEAR, 12, 31)
LAGS = {"D5": 1, "D5_lag2": 2}


def load_total_af(path):
    frame = pd.read_csv(path, usecols=["date", "total_af"], parse_dates=["date"])
    series = frame.set_index("date")["total_af"]
    if series.index.max() > LOCK_DATE:
        raise ValueError(f"storage file runs past the lock date: {series.index.max().date()}")
    if not (series.index.is_unique and series.index.is_monotonic_increasing):
        raise ValueError("storage dates must be unique and increasing")
    return series


def load_baseline(path):
    with open(path, encoding="utf-8") as handle:
        baseline = json.load(handle)["baseline"]
    return int(baseline["start"]), int(baseline["end"])


def lagged(series, dates, lag):
    return series.reindex(pd.DatetimeIndex(dates) - pd.Timedelta(days=lag)).to_numpy(dtype="float64")


def storage_deficit(series, dates, lag, first, last):
    values = lagged(series, dates, lag)
    pools = aggregate.calendar_pools(dates, first, last)
    targets = aggregate.calendar_targets(dates)
    score, params = aggregate.calendar_zscore(values, pools, targets)
    return -score, params


def missing_matches(index, series, dates, lag):
    return bool(np.array_equal(np.isnan(index), np.isnan(lagged(series, dates, lag))))
