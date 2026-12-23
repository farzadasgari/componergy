import holidays
import numpy as np
import pandas as pd

from componergy.daily import config

START = "2015-01-01"
END = config.HOLDOUT_END
YEAR_CENTRE = 2020
GAP_LIMIT_DAYS = 4
PRICE_COLUMN = "price_usd_mmbtu"


def control_dates(start=START, end=END):
    return pd.date_range(start, end, freq="D")


def holiday_flags(dates):
    calendar = holidays.country_holidays("US", subdiv="CA", years=range(dates.year.min(), dates.year.max() + 1))
    return np.array([int(day.date() in calendar) for day in dates])


def carry_forward(prices, dates):
    observed = prices.dropna().sort_index()
    if not observed.index.is_unique:
        raise ValueError("gas price dates must be unique")
    if observed.index.min() > dates[0]:
        raise ValueError("no gas price on or before the first control date")
    position = observed.index.searchsorted(dates, side="right") - 1
    carried = (dates - observed.index[position]).days
    return observed.to_numpy()[position], np.asarray(carried)


def gap_runs(carried):
    carried = np.asarray(carried)
    inside = carried > 0
    edges = np.diff(np.concatenate([[0], inside.astype(int), [0]]))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def long_gap_flags(carried, limit=GAP_LIMIT_DAYS):
    flags = np.zeros(len(carried), dtype=int)
    for start, stop in gap_runs(carried):
        if stop - start > limit:
            flags[start:stop] = 1
    return flags


def build_controls(prices, dates=None):
    dates = control_dates() if dates is None else dates
    price, carried = carry_forward(prices, dates)
    return pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "day_of_week": dates.dayofweek,
            "ca_holiday": holiday_flags(dates),
            "day_of_year": dates.dayofyear,
            "year_centred": dates.year - YEAR_CENTRE,
            "henry_hub_usd_mmbtu": price,
            "gas_carried_days": carried,
            "gas_gap_over_4_days": long_gap_flags(carried),
        }
    )


def season_gap_report(table):
    dates = pd.DatetimeIndex(table["date"])
    season = config.season_mask(dates)
    runs = [(a, b) for a, b in gap_runs(table["gas_carried_days"].to_numpy()) if season[a:b].any()]
    lengths = [int(b - a) for a, b in runs]
    long_runs = [{"first_day": str(dates[a].date()), "days": int(b - a)} for a, b in runs if b - a > GAP_LIMIT_DAYS]
    return {
        "carried_gaps": len(runs),
        "longest_days": max(lengths, default=0),
        "gaps_over_4_days": long_runs,
        "years": [int(dates[season].year.min()), int(dates[season].year.max())],
    }


def read_prices(path):
    frame = pd.read_csv(path, parse_dates=["date"])
    return frame.set_index("date")[PRICE_COLUMN]
