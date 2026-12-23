import json

import numpy as np
import pandas as pd
from scipy import optimize, stats

from componergy.daily import config

YEARS = tuple(range(2018, 2026))
CONTRAST_OUTCOMES = ("O5", "O5_windEIA", "O5_supply", "O2", "O4", "O6")
DRIFT_OUTCOMES = ("O5", "O5_windEIA", "O5_supply")
MEASUREMENT_PAIRS = ("O5_windEIA", "O5_supply")
PRIMARY = "O5"
ERROR_COLUMN = "fcst_err_evening"
LOADED_OUTCOMES = (*CONTRAST_OUTCOMES, ERROR_COLUMN)
CONTROL_COLUMNS = ("day_of_week", "ca_holiday", "day_of_year", "year_centred", "henry_hub_usd_mmbtu")
SHAPES = ("linear", "spline3", "spline4", "spline5", "hinge")
BASE_SHAPE = "spline4"
SEASON_DF = 4
SHAPE_LIMIT = 0.02
LAGS = tuple(range(1, 15))
FLAG = "MEASUREMENT-SENSITIVE"
REML_STARTS = (0.1, 0.5, 1.5)


def load_heat():
    frame = pd.read_csv(config.INDICES_DAILY_PATH, usecols=["date", "H1"], parse_dates=["date"])
    return frame.set_index("date")["H1"].sort_index()


def load_controls():
    frame = pd.read_csv(config.CONTROLS_DAILY_PATH, usecols=["date", *CONTROL_COLUMNS], parse_dates=["date"])
    return frame.set_index("date").sort_index()


def load_outcomes():
    frame = pd.read_csv(config.OUTCOMES_DAILY_PATH, usecols=["date", *LOADED_OUTCOMES], parse_dates=["date"])
    return frame.set_index("date").sort_index()


def heat_reference(heat, stored_p95):
    inside = (heat.index.year >= config.BASELINE_START_YEAR) & (heat.index.year <= config.BASELINE_END_YEAR)
    values = heat[inside & config.season_mask(heat.index)].dropna()
    median, p95 = np.quantile(values, [config.CENTER_PCT, config.HEAT_REF_PCT])
    if not np.isclose(p95, stored_p95, rtol=0, atol=1e-9):
        raise ValueError("the June to September p95 of H1 differs from the stored threshold")
    return {"median": float(median), "p95": float(p95)}


def season_frame(heat, controls, outcomes):
    if outcomes.index.max() > pd.Timestamp(config.BASELINE_END_YEAR, 12, 31):
        raise ValueError("an outcome row is dated after the lock date")
    if outcomes.index.duplicated().any() or controls.index.duplicated().any() or heat.index.duplicated().any():
        raise ValueError("duplicated dates")
    days = outcomes.index[np.isin(outcomes.index.year, YEARS) & config.season_mask(outcomes.index)]
    frame = outcomes.loc[days].join(controls, how="left").join(heat.rename("H1"), how="left")
    if frame[["H1", *CONTROL_COLUMNS]].isna().any().any():
        raise ValueError("a season day has no heat or control value")
    return frame


def spline_knots(values, df):
    return np.quantile(np.asarray(values, dtype=float), np.linspace(0.0, 1.0, df + 1))


def natural_basis(values, knots):
    span = knots[-1] - knots[0]
    z = (np.asarray(values, dtype=float) - knots[0]) / span
    k = (np.asarray(knots, dtype=float) - knots[0]) / span

    def part(j):
        return (np.maximum(z - k[j], 0.0) ** 3 - np.maximum(z - k[-1], 0.0) ** 3) / (k[-1] - k[j])

    return np.column_stack([z] + [part(j) - part(len(k) - 2) for j in range(len(k) - 2)])


def make_spec(rows, median):
    return {
        "median": median,
        "heat_knots": {df: spline_knots(rows["H1"], df) for df in (3, 4, 5)},
        "season_knots": spline_knots(rows["day_of_year"], SEASON_DF),
    }


def heat_columns(h, shape, spec):
    h = np.asarray(h, dtype=float)
    if shape == "linear":
        return (h - spec["median"])[:, None]
    if shape == "hinge":
        return np.column_stack([h - spec["median"], np.maximum(h - spec["median"], 0.0)])
    return natural_basis(h, spec["heat_knots"][int(shape.removeprefix("spline"))])


def design(rows, shape, spec):
    year = rows["year_centred"].to_numpy(dtype=float)
    weekday = rows["day_of_week"].to_numpy()
    blocks = [
        np.ones(len(rows)),
        heat_columns(rows["H1"], shape, spec),
        (rows["H1"].to_numpy(dtype=float) - spec["median"]) * year,
        np.column_stack([(weekday == d).astype(float) for d in range(1, 7)]),
        rows["ca_holiday"].to_numpy(dtype=float),
        natural_basis(rows["day_of_year"], spec["season_knots"]),
        year,
        rows["henry_hub_usd_mmbtu"].to_numpy(dtype=float),
    ]
    return np.column_stack(blocks)


def least_squares(x, y):
    scale = np.sqrt((x**2).sum(axis=0))
    if (scale == 0).any():
        raise ValueError("a design column is zero")
    beta, _, rank, _ = np.linalg.lstsq(x / scale, y, rcond=None)
    if rank < x.shape[1]:
        raise ValueError("the design matrix is rank deficient")
    return beta / scale


def heat_terms(shape):
    width = {"linear": 1, "hinge": 2}.get(shape) or int(shape.removeprefix("spline"))
    return slice(1, 1 + width), 1 + width


def outcome_rows(frame, name):
    return frame[frame[name].notna()]


def contrast_and_drift(rows, name, spec, reference):
    beta = least_squares(design(rows, BASE_SHAPE, spec), rows[name].to_numpy(dtype=float))
    block, trend = heat_terms(BASE_SHAPE)
    ends = heat_columns([reference["median"], reference["p95"]], BASE_SHAPE, spec)
    return np.array([(ends[1] - ends[0]) @ beta[block], beta[trend]])


def jackknife(estimate, groups):
    labels = np.unique(groups)
    full = np.asarray(estimate(np.ones(len(groups), dtype=bool)), dtype=float)
    left_out = np.array([estimate(groups != label) for label in labels], dtype=float)
    count = len(labels)
    error = np.sqrt((count - 1) / count * ((left_out - left_out.mean(axis=0)) ** 2).sum(axis=0))
    return full, error, count


def base_estimates(frame, name, reference):
    rows = outcome_rows(frame, name)
    spec = make_spec(rows, reference["median"])
    full, error, count = jackknife(lambda keep: contrast_and_drift(rows[keep], name, spec, reference), rows.index.year.to_numpy())
    return {"days": len(rows), "summers": count, "estimate": full, "se": error}


def forecast_error_table(frame, reference):
    rows = frame[frame[ERROR_COLUMN].notna()]
    error = rows[ERROR_COLUMN].to_numpy(dtype=float)
    hot = rows["H1"].to_numpy() >= reference["p95"]
    values = [
        ("median absolute error", np.median(np.abs(error)), len(rows)),
        ("90th percentile absolute error", np.quantile(np.abs(error), 0.9), len(rows)),
        ("median signed error, demand minus forecast", np.median(error), len(rows)),
        ("median absolute error, H1 at or above p95", np.median(np.abs(error[hot])), int(hot.sum())),
    ]
    return pd.DataFrame(values, columns=["quantity", "value_mw", "days"])


def loso_rmse(rows, name, shape, spec):
    x = design(rows, shape, spec)
    y = rows[name].to_numpy(dtype=float)
    groups = rows.index.year.to_numpy()
    squared = np.empty(len(rows))
    for label in np.unique(groups):
        held = groups == label
        beta = least_squares(x[~held], y[~held])
        squared[held] = (y[held] - x[held] @ beta) ** 2
    return float(np.sqrt(squared.mean()))


def shape_table(frame, reference):
    rows = outcome_rows(frame, PRIMARY)
    spec = make_spec(rows, reference["median"])
    errors = {shape: loso_rmse(rows, PRIMARY, shape, spec) for shape in SHAPES}
    base = errors[BASE_SHAPE]
    return pd.DataFrame(
        {
            "heat_term": list(SHAPES),
            "loso_rmse_mw": [errors[s] for s in SHAPES],
            "gain_over_spline4": [(base - errors[s]) / base for s in SHAPES],
            "better_by_over_2_percent": [bool((base - errors[s]) / base > SHAPE_LIMIT) for s in SHAPES],
        }
    )


def contrast_table(estimates):
    rows = []
    for name in CONTRAST_OUTCOMES:
        fit = estimates[name]
        value, error = float(fit["estimate"][0]), float(fit["se"][0])
        half = float(stats.t.ppf(0.975, fit["summers"] - 1)) * error
        rows.append(
            {
                "outcome": name,
                "days": fit["days"],
                "summers": fit["summers"],
                "heat_contrast_mw": value,
                "jackknife_se_mw": error,
                "t_df": fit["summers"] - 1,
                "ci95_low_mw": value - half,
                "ci95_high_mw": value + half,
            }
        )
    return pd.DataFrame(rows)


def reml(y, x, z, groups):
    y = np.asarray(y, dtype=float)
    z = np.asarray(z, dtype=float)
    q_basis = np.linalg.qr(np.asarray(x, dtype=float))[0]
    y_scale = y.std()
    z_scale = np.sqrt((z**2).mean(axis=0))
    ys, zs = y / y_scale, z / z_scale
    n, p, q = len(y), q_basis.shape[1], zs.shape[1]
    parts = []
    for label in np.unique(groups):
        inside = groups == label
        xg, yg, zg = q_basis[inside], ys[inside], zs[inside]
        parts.append((xg.T @ xg, xg.T @ yg, yg @ yg, zg.T @ zg, zg.T @ xg, zg.T @ yg))
    lower = np.tril_indices(q)

    def factor(theta):
        out = np.zeros((q, q))
        out[lower] = theta
        return out

    def profile(theta):
        l = factor(theta)
        a, b, c, log_det = np.zeros((p, p)), np.zeros(p), 0.0, 0.0
        for xx, xy, yy, zz, zx, zy in parts:
            inner = np.eye(q) + l.T @ zz @ l
            lzx, lzy = l.T @ zx, l.T @ zy
            solved = np.linalg.solve(inner, np.column_stack([lzx, lzy]))
            a += xx - lzx.T @ solved[:, :p]
            b += xy - lzx.T @ solved[:, p]
            c += yy - lzy @ solved[:, p]
            log_det += np.linalg.slogdet(inner)[1]
        beta = np.linalg.solve(a, b)
        rest = c - b @ beta
        return log_det + np.linalg.slogdet(a)[1] + (n - p) * np.log(rest / (n - p)), rest / (n - p)

    best = None
    for start in REML_STARTS:
        theta = (np.eye(q) * start)[lower]
        first = optimize.minimize(lambda t: profile(t)[0], theta, method="BFGS", options={"gtol": 1e-7})
        second = optimize.minimize(lambda t: profile(t)[0], first.x, method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 4000})
        if best is None or second.fun < best.fun:
            best = second
    sigma2 = profile(best.x)[1]
    l = factor(best.x)
    covariance = sigma2 * (l @ l.T) * np.outer(y_scale / z_scale, y_scale / z_scale)
    return {"sd": np.sqrt(np.diag(covariance)), "covariance": covariance, "residual_sd": float(np.sqrt(sigma2) * y_scale)}


def drift_table(frame, reference, estimates):
    rows = []
    for name in DRIFT_OUTCOMES:
        data = outcome_rows(frame, name)
        spec = make_spec(data, reference["median"])
        x = design(data, BASE_SHAPE, spec)
        z = np.column_stack([np.ones(len(data)), data["H1"].to_numpy(dtype=float) - reference["median"]])
        fit = reml(data[name], x, z, data.index.year.to_numpy())
        rows.append(
            {
                "outcome": name,
                "drift_s_mw_per_c_per_year": float(estimates[name]["estimate"][1]),
                "jackknife_se": float(estimates[name]["se"][1]),
                "tau_slope_mw_per_c": float(fit["sd"][1]),
                "tau_intercept_mw": float(fit["sd"][0]),
            }
        )
    return pd.DataFrame(rows)


def lag_correlation(residual, lag):
    earlier = residual.set_axis(residual.index + pd.Timedelta(days=lag))
    pairs = pd.concat([residual, earlier], axis=1, join="inner").dropna()
    same = pairs.index.year == (pairs.index - pd.Timedelta(days=lag)).year
    pairs = pairs[same]
    return float(pairs.iloc[:, 0].corr(pairs.iloc[:, 1])), len(pairs)


def noise_tables(frame, reference):
    rows = outcome_rows(frame, PRIMARY)
    spec = make_spec(rows, reference["median"])
    x = design(rows, BASE_SHAPE, spec)
    y = rows[PRIMARY].to_numpy(dtype=float)
    residual = pd.Series(y - x @ least_squares(x, y), index=rows.index)
    heat = rows["H1"].to_numpy(dtype=float)
    edges = np.quantile(heat, [1 / 3, 2 / 3])
    third = np.searchsorted(edges, heat, side="left")
    values = [("residual sd", float(np.sqrt((residual**2).sum() / (len(rows) - x.shape[1]))), len(rows))]
    for code, label in enumerate(("lower", "middle", "upper")):
        inside = third == code
        values.append((f"residual sd, {label} third of H1", float(residual[inside].std(ddof=1)), int(inside.sum())))
    means = residual.groupby(residual.index.year).mean()
    values.append(("between-summer sd of residual means", float(means.std(ddof=1)), len(rows)))
    noise = pd.DataFrame(values, columns=["quantity", "value_mw", "days"])
    autocorrelation = pd.DataFrame([(lag, *lag_correlation(residual, lag)) for lag in LAGS], columns=["lag_days", "correlation", "pairs"])
    return noise, autocorrelation


def within_slope(difference, heat, groups):
    labels = np.unique(groups)
    x = np.column_stack([(groups == g).astype(float) for g in labels] + [heat])
    return least_squares(x, difference)[-1], x


def measurement_row(frame, other, reference):
    rows = frame[frame[[PRIMARY, other]].notna().all(axis=1)]
    difference = (rows[PRIMARY] - rows[other]).to_numpy(dtype=float)
    heat = rows["H1"].to_numpy(dtype=float) - reference["median"]
    groups = rows.index.year.to_numpy()
    full, error, count = jackknife(lambda keep: within_slope(difference[keep], heat[keep], groups[keep])[0], groups)
    x = within_slope(difference, heat, groups)[1]
    spread = reml(difference, x, heat[:, None], groups)["sd"][0]
    own = [np.polyfit(heat[groups == g], difference[groups == g], 1)[0] for g in np.unique(groups)]
    return {
        "difference": f"{PRIMARY} - {other}",
        "days": len(rows),
        "summers": count,
        "pooled_slope_mw_per_c": float(full),
        "jackknife_se": float(error),
        "between_summer_sd_reml": float(spread),
        "between_summer_sd_of_separate_fits": float(np.std(own, ddof=1)),
    }


def measurement_flag(contrasts, error_table):
    values = contrasts.set_index("outcome").loc[list(DRIFT_OUTCOMES), "heat_contrast_mw"]
    spread = float(values.max() - values.min())
    limit = float(error_table["value_mw"].iloc[0])
    return {"largest_contrast_difference_mw": spread, "u1_median_absolute_error_mw": limit, "flag": FLAG if spread > limit else "not flagged"}


def analyse(frame, reference):
    estimates = {name: base_estimates(frame, name, reference) for name in CONTRAST_OUTCOMES}
    noise, autocorrelation = noise_tables(frame, reference)
    tables = {
        "u1": forecast_error_table(frame, reference),
        "u2": shape_table(frame, reference),
        "u3": contrast_table(estimates),
        "u4": drift_table(frame, reference, estimates),
        "u5": noise,
        "u5_lags": autocorrelation,
        "u6": pd.DataFrame([measurement_row(frame, other, reference) for other in MEASUREMENT_PAIRS]),
    }
    return tables, measurement_flag(tables["u3"], tables["u1"])


def load_season():
    heat = load_heat()
    stored = json.loads(config.INDICES_PARAMS_PATH.read_text(encoding="utf-8"))["thresholds"]["H1_p95"]
    reference = heat_reference(heat, stored)
    return season_frame(heat, load_controls(), load_outcomes()), reference
