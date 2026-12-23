import numpy as np
import pandas as pd

from componergy.daily import config
from componergy.daily.data import caiso_fuel, eia930

FIRST_YEAR = 2015
LAST_YEAR = 2025
LOCK_DATE = pd.Timestamp("2025-12-31")
EVENING_HOURS = tuple(range(config.EVENING_START_HOUR, config.EVENING_END_HOUR + 1))
CLOSURE_LIMIT_MW = 500.0
IDENTITY_TOLERANCE_MW = 1e-6
FUEL_PERIODS = "fuel (correlation)"
DEMAND_PERIODS = "demand (correlation)"
FORECAST_COLUMN = "Demand Forecast (MW)"
DEMAND_COLUMN = "Demand (MW) (Adjusted)"
STAMP_COLUMN = "UTC Time at End of Hour"
OUTCOMES = ("O1", "O1_eia", "O2", "O2_reported", "O3", "O4", "O5", "O5_windEIA", "O6", "closure_evening", "fcst_err_evening")
REASONS = ("no_source_data", "missing_hours", "second_source_blank")


def jjas_days(first=FIRST_YEAR, last=LAST_YEAR):
    days = pd.date_range(f"{first}-01-01", f"{last}-12-31", freq="D")
    return days[config.season_mask(days)]


def local_clock(utc_end):
    start = caiso_fuel.local_start(pd.DatetimeIndex(utc_end))
    return start.normalize(), np.asarray(start.hour)


def day_length(days):
    return np.array([len(caiso_fuel.utc_hours_of(day.date())) for day in pd.DatetimeIndex(days)])


def assert_locked(series):
    if len(series) and local_clock(series.index)[0].max() > LOCK_DATE:
        raise ValueError("an outcome source runs past the lock date")
    if series.index.duplicated().any():
        raise ValueError("an outcome source has duplicated hours")


def evening_mean(series, days):
    assert_locked(series)
    day, hour = local_clock(series.index)
    inside = np.isin(hour, EVENING_HOURS)
    grouped = series[inside].groupby(day[inside])
    values = grouped.mean()[grouped.count() == len(EVENING_HOURS)]
    return values.reindex(days)


def daily_complete(series, days, how):
    assert_locked(series)
    day, _ = local_clock(series.index)
    grouped = series.groupby(day)
    values = grouped.sum(min_count=1) if how == "sum" else grouped.max()
    count = grouped.count().reindex(days, fill_value=0)
    return values.reindex(days).where(count.to_numpy() == day_length(days))


def days_present(series, days):
    day, _ = local_clock(series.index)
    return np.asarray(days.isin(day))


def periods_from_table(table, name):
    rows = table[table["series"] == name]
    if rows.empty:
        raise ValueError(f"no re-stamping periods named {name}")
    return [{"first_day": pd.Timestamp(r.first_day), "shift": int(r.shift)} for r in rows.itertuples()]


def restamp(series, date, periods):
    return caiso_fuel.restamp(series, date, periods)


def forecast_clock(demand, forecast):
    correlations, hours = caiso_fuel.shift_correlations(demand, forecast)
    return {"best_shift": caiso_fuel.best_shift(correlations), "hours": hours, "r": correlations}


def require_shared_clock(check):
    if check["best_shift"] != 0:
        raise caiso_fuel.Stop(f"forecast and demand do not share one clock: {check}")


def build_outcomes(caiso, demand, eia_demand, eia_wind, forecast_error, days):
    hydro = caiso_fuel.parts_sum(caiso, caiso_fuel.HYDRO_PARTS)
    gas_defined = caiso["r_caiso_mw"] - caiso["imports"] - caiso["batteries"]
    gas_reported = caiso_fuel.parts_sum(caiso, ("natural_gas", "coal"))
    r_wind_eia = caiso["r_caiso_mw"] + caiso["wind"] - eia_wind.reindex(caiso.index)
    table = pd.DataFrame(index=days)
    table["O1"] = daily_complete(demand, days, "max")
    table["O1_eia"] = daily_complete(eia_demand, days, "max")
    table["O2"] = evening_mean(gas_defined, days)
    table["O2_reported"] = evening_mean(gas_reported, days)
    table["O3"] = daily_complete(hydro, days, "sum")
    table["O4"] = evening_mean(caiso["imports"], days)
    table["O5"] = evening_mean(caiso["r_caiso_mw"], days)
    table["O5_windEIA"] = evening_mean(r_wind_eia, days)
    table["O6"] = evening_mean(caiso["batteries"], days)
    table["closure_evening"] = evening_mean(caiso["closure_caiso_mw"], days)
    table["fcst_err_evening"] = evening_mean(forecast_error, days)
    table["battery_includes_hybrid"] = (days < pd.Timestamp(caiso_fuel.HYBRID_UNTIL)).astype(int)
    table["hours_in_day"] = day_length(days)
    day, _ = local_clock(hydro.index)
    present = hydro.groupby(day).count().reindex(days, fill_value=0).to_numpy()
    table["O3_missing_hour"] = (present < table["hours_in_day"].to_numpy()).astype(int)

    sources = {name: caiso["r_caiso_mw"] for name in OUTCOMES}
    sources["O1"] = demand
    sources["O1_eia"] = eia_demand
    sources["fcst_err_evening"] = forecast_error
    reasons = {}
    for name in OUTCOMES:
        missing = table[name].isna().to_numpy()
        present = days_present(sources[name], days)
        reason = np.where(missing & ~present, "no_source_data", np.where(missing, "missing_hours", ""))
        if name == "O5_windEIA":
            reason = np.where(missing & table["O5"].notna().to_numpy(), "second_source_blank", reason)
        reasons[name] = pd.Series(reason, index=days)
    return table, pd.DataFrame(reasons)


def coverage_table(table, reasons):
    rows = []
    years = table.index.year
    for name in OUTCOMES:
        for year in sorted(set(years)):
            inside = years == year
            row = {"outcome": name, "year": int(year), "jjas_days": int(inside.sum()), "days_with_value": int(table.loc[inside, name].notna().sum())}
            for reason in REASONS:
                row[reason] = int((reasons.loc[inside, name] == reason).sum())
            rows.append(row)
    return pd.DataFrame(rows)


def identity_check(table):
    defined = table[["O2", "O4", "O5", "O6"]].dropna()
    residual = (defined["O5"] - (defined["O2"] + defined["O4"] + defined["O6"])).abs()
    return {"days": len(defined), "max_abs_residual_mw": float(residual.max()) if len(defined) else None}


def wind_difference_by_year(table):
    difference = (table["O5"] - table["O5_windEIA"]).dropna()
    return {int(year): float(group.median()) for year, group in difference.groupby(difference.index.year)}


def closure_share_by_year(table):
    closure = table["closure_evening"].dropna()
    within = closure.abs() < CLOSURE_LIMIT_MW
    return {int(year): float(group.mean()) for year, group in within.groupby(closure.index.year)}


def read_hourly(path, columns):
    frame = pd.read_csv(path, usecols=["utc_time", *columns], parse_dates=["utc_time"])
    return frame.set_index("utc_time")[list(columns)].sort_index()


def load_caiso():
    fuel = read_hourly(config.CAISO_HOURLY_PATH, ["wind", "small_hydro", "large_hydro", "coal", "natural_gas", "batteries", "imports"])
    r = read_hourly(config.CAISO_R_PATH, ["r_caiso_mw", "closure_caiso_mw"])
    if not fuel.index.equals(r.index):
        raise ValueError("the CAISO fuel and R tables do not share their hours")
    return fuel.join(r)


def load_demand():
    return read_hourly(config.CAISO_DEMAND_PATH, ["demand_mw"])["demand_mw"]


def load_forecast():
    raw = pd.read_csv(config.EIA930_CISO_PATH, usecols=[STAMP_COLUMN, FORECAST_COLUMN, DEMAND_COLUMN], dtype=str, keep_default_na=False)
    stamps = pd.DatetimeIndex(eia930.parse_times(raw[STAMP_COLUMN]))
    frame = pd.DataFrame(
        {"demand": eia930.to_number(raw[DEMAND_COLUMN]).to_numpy(), "forecast": eia930.to_number(raw[FORECAST_COLUMN]).to_numpy()},
        index=stamps,
    )
    return frame.sort_index()


def load_sources():
    periods = pd.read_csv(config.CAISO_ALIGNMENT_PATH)
    eia = caiso_fuel.eia_table()
    forecast = load_forecast()
    check = forecast_clock(forecast["demand"], forecast["forecast"])
    require_shared_clock(check)
    sources = {
        "caiso": load_caiso(),
        "demand": load_demand(),
        "eia_demand": restamp(eia["demand"], eia["date"], periods_from_table(periods, DEMAND_PERIODS)),
        "eia_wind": restamp(eia["wind"], eia["date"], periods_from_table(periods, FUEL_PERIODS)),
        "forecast_error": forecast["demand"] - forecast["forecast"],
    }
    return sources, check
