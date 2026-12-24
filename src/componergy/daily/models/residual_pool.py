import os

import numpy as np
import pandas as pd

from componergy.daily import config
from componergy.daily.models import heat_only

OUTCOME = "O5"
LAGS = (1, 7, 14)
RANK_TOLERANCE = 1e-9


def load_outcome():
    frame = pd.read_csv(config.OUTCOMES_DAILY_PATH, usecols=["date", OUTCOME], parse_dates=["date"])
    return frame.set_index("date")[[OUTCOME]].sort_index()


def baseline_median(heat):
    inside = (heat.index.year >= config.BASELINE_START_YEAR) & (heat.index.year <= config.BASELINE_END_YEAR)
    return float(np.quantile(heat[inside & config.season_mask(heat.index)].dropna(), config.CENTER_PCT))


def season_days(years):
    days = pd.date_range(f"{years[0]}-01-01", f"{years[-1]}-12-31", freq="D")
    return days[config.season_mask(days)]


def load_climate(columns):
    frame = pd.read_csv(config.INDICES_DAILY_PATH, usecols=["date", *columns], parse_dates=["date"])
    return frame.set_index("date").sort_index()


def heat_inputs(climate, days, candidate):
    terms = config.S3B_TERMS[candidate]
    out = {}
    if "lag" in terms:
        for lag in (1, 2):
            out[f"lag{lag}"] = climate["H1"].reindex(days - pd.Timedelta(days=lag)).to_numpy(dtype=float)
    if "night" in terms:
        out["night"] = climate["H2"].reindex(days).to_numpy(dtype=float)
    if not all(np.isfinite(values).all() for values in out.values()):
        raise ValueError("a day has no lagged or night heat value")
    return out


def spline_columns(inputs, knots):
    out = {}
    for name, values in inputs.items():
        basis = heat_only.natural_basis(values, knots[name])
        out.update({f"{name}_{j + 1}": basis[:, j] for j in range(basis.shape[1])})
    return out


def calendar_columns(rows, season_knots, candidate):
    terms = config.S3B_TERMS[candidate]
    out = {}
    if "season_year" in terms:
        basis = heat_only.natural_basis(rows["day_of_year"], season_knots) * rows["year_centred"].to_numpy(dtype=float)[:, None]
        out.update({f"season_year_{j + 1}": basis[:, j] for j in range(basis.shape[1])})
    if "trend" in terms:
        day = rows["day_of_year"].to_numpy(dtype=float) - config.S3B_TREND_CENTRE_DAY
        for i, year in enumerate(np.unique(rows.index.year)):
            out[f"trend_{i}"] = day * (rows.index.year == year)
    return out


def rank(x):
    s = np.linalg.svd(x / np.maximum(np.sqrt((x**2).sum(axis=0)), 1e-300), compute_uv=False)
    return int((s > RANK_TOLERANCE * s[0]).sum())


def add_identified(x, columns):
    kept, dropped = [], []
    for name, column in columns.items():
        trial = np.column_stack([x, column])
        if rank(trial) > rank(x):
            x = trial
            kept.append(name)
        else:
            dropped.append(name)
    return x, kept, dropped


def fit_model(frame, median, candidate="C0", climate=None):
    rows = heat_only.outcome_rows(frame, OUTCOME)
    spec = heat_only.make_spec(rows, median)
    base = heat_only.design(rows, heat_only.BASE_SHAPE, spec)
    inputs = heat_inputs(climate, rows.index, candidate)
    knots = {name: heat_only.spline_knots(values, config.S3B_SPLINE_DF) for name, values in inputs.items()}
    splines = spline_columns(inputs, knots)
    x, kept, dropped = add_identified(base, {**splines, **calendar_columns(rows, spec["season_knots"], candidate)})
    y = rows[OUTCOME].to_numpy(dtype=float)
    beta = heat_only.least_squares(x, y)
    width = base.shape[1]
    return {
        "rows": rows,
        "spec": spec,
        "x": x,
        "y": y,
        "beta": beta,
        "residual": pd.Series(y - x @ beta, index=rows.index),
        "knots": knots,
        "spline_coefficients": np.array([beta[width + kept.index(n)] if n in kept else 0.0 for n in splines]),
        "dropped": dropped,
    }


def fit(frame, median):
    model = fit_model(frame, median)
    return model["rows"], model["spec"], model["beta"], model["residual"]


def slope_numbers(model, median):
    rows = model["rows"]
    z = np.column_stack([np.ones(len(rows)), rows["H1"].to_numpy(dtype=float) - median])
    spread = heat_only.reml(model["y"], model["x"], z, rows.index.year.to_numpy())["sd"][1]
    drift = model["beta"][heat_only.heat_terms(heat_only.BASE_SHAPE)[1]]
    return float(spread), float(drift)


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


def build_candidate(candidate="C0"):
    columns = ["H1", "H2"] if "night" in config.S3B_TERMS[candidate] else ["H1"]
    climate = load_climate(columns)
    heat = climate["H1"]
    controls = heat_only.load_controls()
    median = baseline_median(heat)
    frame = heat_only.season_frame(heat, controls, load_outcome())
    model = fit_model(frame, median, candidate, climate)
    rows, spec = model["rows"], model["spec"]
    days = season_days(config.S3A_YEARS)
    table = controls.reindex(days).join(heat.rename("H1"), how="left")
    if table[["H1", *heat_only.CONTROL_COLUMNS]].isna().any().any():
        raise ValueError("a sample day has no heat or control value")
    coefficients = curve_coefficients(model["beta"])
    series = anonymous_series(within_summer(model["residual"], rows["H1"]), config.S3A_POOL_YEARS)
    arrays = {f"pool_{i}": values for i, values in enumerate(series)}
    arrays["curve"] = curve(table, coefficients, spec)
    arrays["curve_coefficients"] = coefficients
    arrays["heat_knots"] = spec["heat_knots"][4]
    arrays["season_knots"] = spec["season_knots"]
    if model["knots"]:
        splines = spline_columns(heat_inputs(climate, days, candidate), model["knots"])
        arrays["curve"] = arrays["curve"] + np.column_stack(list(splines.values())) @ model["spline_coefficients"]
        arrays["spline_coefficients"] = model["spline_coefficients"]
        arrays["spline_knots"] = np.array(list(model["knots"].values()))
    return arrays, summary(series), model


def build():
    arrays, numbers, _ = build_candidate()
    return arrays, numbers


def build_s3b(candidate):
    arrays, numbers, model = build_candidate(candidate)
    spread, drift = slope_numbers(model, model["spec"]["median"])
    arrays["tau"] = np.array(spread)
    arrays["drift"] = np.array(drift)
    arrays["summary"] = np.array(list(numbers.values()))
    return arrays, model["dropped"]


def save(arrays, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    with open(tmp_path, "wb") as handle:
        np.savez(handle, **arrays)
    os.replace(tmp_path, path)
