import os

import numpy as np
import pandas as pd

from componergy.daily import config
from componergy.daily.models import heat_only

OUTCOME = "O5"
LAGS = (1, 7, 14)


def load_outcome():
    frame = pd.read_csv(config.OUTCOMES_DAILY_PATH, usecols=["date", OUTCOME], parse_dates=["date"])
    return frame.set_index("date")[[OUTCOME]].sort_index()


def baseline_median(heat):
    inside = (heat.index.year >= config.BASELINE_START_YEAR) & (heat.index.year <= config.BASELINE_END_YEAR)
    return float(np.quantile(heat[inside & config.season_mask(heat.index)].dropna(), config.CENTER_PCT))


def season_days(years):
    days = pd.date_range(f"{years[0]}-01-01", f"{years[-1]}-12-31", freq="D")
    return days[config.season_mask(days)]


def fit(frame, median):
    rows = heat_only.outcome_rows(frame, OUTCOME)
    spec = heat_only.make_spec(rows, median)
    x = heat_only.design(rows, heat_only.BASE_SHAPE, spec)
    y = rows[OUTCOME].to_numpy(dtype=float)
    beta = heat_only.least_squares(x, y)
    return rows, spec, beta, pd.Series(y - x @ beta, index=rows.index)


def within_summer(residual, heat):
    out = residual.copy()
    for year in np.unique(residual.index.year):
        days = residual.index[residual.index.year == year]
        x = np.column_stack([np.ones(len(days)), heat.loc[days].to_numpy(dtype=float)])
        y = residual.loc[days].to_numpy(dtype=float)
        out.loc[days] = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
    return out


def curve_coefficients(beta):
    block, trend = heat_only.heat_terms(heat_only.BASE_SHAPE)
    calendar = trend + 1
    width = 6 + 1 + heat_only.SEASON_DF
    return np.concatenate([beta[:1], beta[block], beta[calendar : calendar + width]])


def curve(rows, coefficients, spec):
    weekday = rows["day_of_week"].to_numpy()
    x = np.column_stack(
        [
            np.ones(len(rows)),
            heat_only.heat_columns(rows["H1"], heat_only.BASE_SHAPE, spec),
            np.column_stack([(weekday == d).astype(float) for d in range(1, 7)]),
            rows["ca_holiday"].to_numpy(dtype=float),
            heat_only.natural_basis(rows["day_of_year"], spec["season_knots"]),
        ]
    )
    return x @ coefficients


def anonymous_series(residual, years, seed=config.SEED_RESAMPLING):
    series = [residual.reindex(season_days((year,))).to_numpy(dtype=float) for year in years]
    order = np.random.default_rng(seed).permutation(len(series))
    return [series[i] for i in order]


def summary(series):
    values = np.concatenate(series)
    out = {"residual_sd_mw": float(np.sqrt(np.nanmean(values**2)))}
    for lag in LAGS:
        first = np.concatenate([s[:-lag] for s in series])
        second = np.concatenate([s[lag:] for s in series])
        both = np.isfinite(first) & np.isfinite(second)
        out[f"autocorrelation_lag_{lag}"] = float(np.corrcoef(first[both], second[both])[0, 1])
    return out


def build():
    heat = heat_only.load_heat()
    controls = heat_only.load_controls()
    median = baseline_median(heat)
    frame = heat_only.season_frame(heat, controls, load_outcome())
    rows, spec, beta, residual = fit(frame, median)
    days = season_days(config.S3A_YEARS)
    climate = controls.reindex(days).join(heat.rename("H1"), how="left")
    if climate[["H1", *heat_only.CONTROL_COLUMNS]].isna().any().any():
        raise ValueError("a sample day has no heat or control value")
    coefficients = curve_coefficients(beta)
    series = anonymous_series(within_summer(residual, rows["H1"]), config.S3A_POOL_YEARS)
    arrays = {f"pool_{i}": values for i, values in enumerate(series)}
    arrays["curve"] = curve(climate, coefficients, spec)
    arrays["curve_coefficients"] = coefficients
    arrays["heat_knots"] = spec["heat_knots"][4]
    arrays["season_knots"] = spec["season_knots"]
    return arrays, summary(series)


def save(arrays, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    with open(tmp_path, "wb") as handle:
        np.savez(handle, **arrays)
    os.replace(tmp_path, path)
