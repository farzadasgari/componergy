import numpy as np
import pandas as pd
from scipy import stats

from componergy.daily import config

HEAT_OUTCOMES = ("O5", "O2", "O4", "O6", "O1", "O2_reported")
LEVEL_OUTCOMES = ("O2", "O4", "O6")
INTERACTION_OUTCOMES = ("O5", "O5_windEIA", "O5_supply", "O2", "O4", "O6")
DRYNESS_OUTCOMES = ("O5", "O3")
ROBUST_OUTCOMES = ("O2", "O6")
OUTCOMES = ("O1", "O2", "O2_reported", "O3", "O4", "O5", "O5_windEIA", "O5_supply", "O6")
CONTROLS = ("day_of_week", "ca_holiday", "day_of_year", "year_centred", "henry_hub_usd_mmbtu")
SOURCES = {"gas": "O2", "imports": "O4", "batteries": "O6"}
NEED_PARTS = ("O5", "O2", "O4", "O6")
IDENTITY_LIMIT_MW = 1.0
RANK_TOLERANCE = 1e-9
HOURLY_TOLERANCE_MW = 0.003
KNOWN_REPLICATES = 2000
KNOWN_SLOPE = 600.0
KNOWN_INTERACTION = 80.0
KNOWN_DRIFT = -30.0
KNOWN_SPREAD = 55.0
KNOWN_NOISE_SD = 1500.0
KNOWN_NOISE_AR = 0.5


def natural_spline(values, knots):
    x = np.asarray(values, dtype=float)
    k = np.asarray(knots, dtype=float)
    width = k[-1] - k[0]

    def tail(knot):
        return np.clip((x - knot) / width, 0.0, None) ** 3

    def ratio(j):
        return (tail(k[j]) - tail(k[-1])) / ((k[-1] - k[j]) / width)

    last = ratio(len(k) - 2)
    return np.column_stack([(x - k[0]) / width, *[ratio(j) - last for j in range(len(k) - 2)]])


def quantile_knots(values, df):
    return np.quantile(np.asarray(values, dtype=float), np.linspace(0.0, 1.0, df + 1))


def spline(values, df):
    return natural_spline(values, quantile_knots(values, df))


def unit_columns(x):
    scale = np.linalg.norm(x, axis=0)
    return x / np.where(scale > 0, scale, 1.0), np.where(scale > 0, scale, 1.0)


def matrix_rank(x):
    s = np.linalg.svd(unit_columns(x)[0], compute_uv=False)
    return int((s > RANK_TOLERANCE * s[0]).sum())


def append_identified(x, optional):
    absorbed = []
    for name, column in optional.items():
        trial = np.column_stack([x, column])
        if matrix_rank(trial) == trial.shape[1]:
            x = trial
        else:
            absorbed.append(name)
    return x, absorbed


def coefficient_map(x):
    scaled, scale = unit_columns(x)
    if matrix_rank(x) < x.shape[1]:
        raise ValueError("the design matrix is rank deficient")
    return np.linalg.pinv(scaled) / scale[:, None]


def season_days(years=config.R1_YEARS):
    days = pd.date_range(f"{years[0]}-01-01", f"{years[-1]}-12-31", freq="D")
    return days[config.season_mask(days)]


def read_dated(path, columns):
    frame = pd.read_csv(path, usecols=["date", *columns], parse_dates=["date"])
    frame = frame.set_index("date").sort_index()
    if frame.index.duplicated().any():
        raise ValueError(f"duplicated dates in {path.name}")
    return frame


def load_climate(last_year=config.BASELINE_END_YEAR):
    climate = read_dated(config.INDICES_DAILY_PATH, ("H1", "H2", "D1"))
    climate = climate[climate.index.year <= last_year]
    return climate.assign(
        lag1=climate["H1"].shift(1, freq="D").reindex(climate.index),
        lag2=climate["H1"].shift(2, freq="D").reindex(climate.index),
    ).assign(H1_mean3=lambda t: t[["H1", "lag1", "lag2"]].mean(axis=1, skipna=False))


def baseline(climate):
    years = climate.index.year
    rows = climate[(years >= config.BASELINE_START_YEAR) & (years <= config.BASELINE_END_YEAR) & config.season_mask(climate.index)]
    out = {}
    for name in ("H1", "H2", "H1_mean3"):
        values = rows[name].dropna()
        out[name] = tuple(float(v) for v in np.quantile(values, [config.CENTER_PCT, config.HEAT_REF_PCT]))
    out["H1_unrounded"] = out["H1"]
    out["H1"] = (config.R1_CENTRE_C, config.R1_HOT_C)
    if not np.allclose(out["H1"], out["H1_unrounded"], rtol=0, atol=1e-3):
        raise ValueError("the fixed heat constants do not match the baseline quantiles")
    out["D1"] = tuple(float(v) for v in np.quantile(rows["D1"].dropna(), [config.CENTER_PCT, config.DRYNESS_REF_PCT]))
    return out


def load_frame(climate):
    outcomes = read_dated(config.OUTCOMES_DAILY_PATH, OUTCOMES)
    if outcomes.index.max() > pd.Timestamp(config.BASELINE_END_YEAR, 12, 31):
        raise ValueError("an outcome row is dated after the lock date")
    controls = read_dated(config.CONTROLS_DAILY_PATH, CONTROLS)
    days = season_days()
    frame = outcomes.reindex(days).join(controls).join(climate)
    if frame[[*CONTROLS, *climate.columns]].isna().any().any():
        raise ValueError("a season day has no climate or control value")
    return frame


def local_start(utc_end):
    start = pd.to_datetime(utc_end, utc=True) - pd.Timedelta(hours=1)
    return start.dt.tz_convert(config.LOCAL_TZ).dt.tz_localize(None)


def hourly_sources(fuel, residual):
    table = fuel.merge(residual, on="utc_time", how="inner", validate="one_to_one")
    if len(table) != len(fuel) or len(table) != len(residual):
        raise ValueError("the hourly tables do not share their hours")
    local = local_start(table["utc_time"])
    return pd.DataFrame(
        {
            "date": local.dt.normalize(),
            "hour": local.dt.hour,
            "gas": table["r_caiso_mw"] - table["imports"] - table["batteries"],
            "imports": table["imports"],
            "batteries": table["batteries"],
        }
    )


def load_hours():
    fuel = pd.read_csv(config.CAISO_HOURLY_PATH, usecols=["utc_time", "imports", "batteries"])
    residual = pd.read_csv(config.CAISO_R_PATH, usecols=["utc_time", "r_caiso_mw"])
    table = hourly_sources(fuel, residual)
    if table["date"].max() > pd.Timestamp(config.BASELINE_END_YEAR, 12, 31):
        raise ValueError("an hourly row is dated after the lock date")
    return table[table["date"].isin(season_days())]


def hour_mean(hours, source, chosen, days=None):
    part = hours[hours["hour"].isin(chosen)]
    grouped = part.groupby("date")[source]
    return grouped.mean().where(grouped.count() == len(chosen)).reindex(season_days() if days is None else days)


def calendar_columns(rows, season):
    weekday = rows["day_of_week"].to_numpy()
    fixed = [np.column_stack([(weekday == d).astype(float) for d in range(1, 7)]), rows["ca_holiday"].to_numpy(dtype=float)]
    day = rows["day_of_year"].to_numpy(dtype=float)
    if season == "common":
        fixed.append(spline(day, config.R1_SPLINE_DF))
    else:
        years = rows.index.year.to_numpy()
        basis = spline(day, config.R1_SUMMER_SEASON_DF)
        fixed += [basis * (years == y)[:, None] for y in np.unique(years)]
    return np.column_stack(fixed)


def heat_controls(rows):
    out = {}
    for name in ("lag1", "lag2", "H2"):
        basis = spline(rows[name], config.S3B_SPLINE_DF)
        out.update({f"{name}_{j + 1}": basis[:, j] for j in range(basis.shape[1])})
    return out


def shared_columns(rows):
    return {name: rows[column].to_numpy(dtype=float) for name, column in (("year", "year_centred"), ("D1", "D1"), ("Henry Hub", "henry_hub_usd_mmbtu"))}


def first_stage(rows, levels, measure="H1", c2=False, season="common"):
    centre, hot = levels[measure]
    heat = rows[measure].to_numpy(dtype=float)
    years = rows.index.year.to_numpy()
    labels = np.unique(years)
    inside = (years[:, None] == labels).astype(float)
    knots = quantile_knots(heat, config.R1_SPLINE_DF)
    curve = natural_spline(heat, knots)[:, 1:]
    x = np.column_stack([inside, inside * (heat - centre)[:, None], curve, calendar_columns(rows, season)])
    optional = shared_columns(rows)
    if c2:
        optional.update(heat_controls(rows))
    x, absorbed = append_identified(x, optional)
    count = len(labels)
    ends = natural_spline([centre, hot], knots)[:, 1:]
    contrast = np.zeros((count, x.shape[1]))
    contrast[:, count : 2 * count] = np.eye(count) * (hot - centre)
    contrast[:, 2 * count : 2 * count + curve.shape[1]] = ends[1] - ends[0]
    slope = np.zeros_like(contrast)
    slope[:, count : 2 * count] = np.eye(count)
    return {"x": x, "years": labels, "contrast": contrast, "slope": slope, "absorbed": absorbed}


def t_interval(estimate, error, df):
    half = stats.t.ppf(0.975, df) * error
    return estimate - half, estimate + half


def summer_table(frame):
    grouped = frame.groupby(frame.index.year)
    return pd.DataFrame({"dryness": grouped["D1"].mean(), "year": grouped["year_centred"].first().astype(float)})


def second_stage(slopes, years, summers, era="linear"):
    table = summers.loc[years]
    time = table["year"].to_numpy() if era == "linear" else (np.asarray(years) >= config.R1_STEP_YEAR).astype(float)
    z = np.column_stack([np.ones(len(years)), table["dryness"], time])
    inverse = coefficient_map(z)
    beta = inverse @ slopes
    rest = slopes - z @ beta
    df = len(years) - z.shape[1]
    variance = (rest**2).sum(axis=0) / df
    error = np.sqrt(np.multiply.outer(np.diag(inverse @ inverse.T), variance))
    return beta, error, df


def fit(frame, outcome, levels, **options):
    rows = frame[frame[outcome].notna()]
    stage = first_stage(rows, levels, **options)
    beta = coefficient_map(stage["x"]) @ rows[outcome].to_numpy(dtype=float)
    return {"rows": rows, "stage": stage, "contrasts": stage["contrast"] @ beta, "slopes": stage["slope"] @ beta, "years": stage["years"]}


def mean_interval(values):
    count = len(values)
    centre = float(np.mean(values))
    low, high = t_interval(centre, np.std(values, ddof=1) / np.sqrt(count), count - 1)
    return {"summers": count, "mean": centre, "low": float(low), "high": float(high), "t_df": count - 1}


def change_interval(result, summers, scale):
    beta, error, df = second_stage(result["slopes"], result["years"], summers)
    low, high = t_interval(beta[2], error[2], df)
    out = {"change": beta[2] * scale, "low": low * scale, "high": high * scale, "t_df": df}
    return {key: float(value) if key != "t_df" else int(value) for key, value in out.items()}


def heat_tables(frame, levels):
    summers = summer_table(frame)
    span = levels["H1"][1] - levels["H1"][0]
    years = np.unique(frame.index.year)
    by_summer, means, changes = [], [], []
    for name in HEAT_OUTCOMES:
        result = fit(frame, name, levels)
        by_summer += [{"outcome": name, "year": int(y), "contrast_mw": c, "slope_mw_per_c": b} for y, c, b in zip(result["years"], result["contrasts"], result["slopes"])]
        means.append({"outcome": name, "days": len(result["rows"]), **mean_interval(result["contrasts"])})
        changes.append({"outcome": name, **change_interval(result, summers, int(years[-1] - years[0]) * span)})
    return pd.DataFrame(by_summer), pd.DataFrame(means), pd.DataFrame(changes)


def level_table(frame):
    low, high = config.R1_TYPICAL_C
    typical = frame["H1"].between(low, high)
    rows = []
    for name in LEVEL_OUTCOMES:
        for label, part in (("all", frame), ("typical", frame[typical])):
            values = part[name].dropna()
            grouped = values.groupby(values.index.year)
            rows += [{"outcome": name, "days": label, "year": int(y), "count": int(n), "mean_mw": m} for y, n, m in zip(grouped.size().index, grouped.size(), grouped.mean())]
    return pd.DataFrame(rows)


def interaction_factor(frame, levels):
    heat = frame["H1"]
    hot = heat >= config.R1_HOT_C
    typical = heat.between(*config.R1_TYPICAL_C)
    return float((levels["D1"][1] - levels["D1"][0]) * (heat[hot].mean() - heat[typical].mean()))


def classify(low, high, limit=config.SESOI_MW):
    inside = low >= -limit and high <= limit
    if low > 0 or high < 0:
        return "smaller than SESOI" if inside else ("super-additive" if low > 0 else "sub-additive")
    return "additive" if inside else "inconclusive"


def interaction_row(result, summers, factor, era):
    beta, error, df = second_stage(result["slopes"], result["years"], summers, era)
    low, high = t_interval(beta[1], error[1], df)
    low, high = float(low * factor), float(high * factor)
    return {"x_obs_mw": float(beta[1] * factor), "low": low, "high": high, "t_df": int(df), "class": classify(low, high)}


def interaction_tables(frame, levels):
    factor = interaction_factor(frame, levels)
    summers = summer_table(frame)
    rows, dropped = [], []
    for name in INTERACTION_OUTCOMES:
        result = fit(frame, name, levels, c2=True)
        for era in ("linear", "step"):
            rows.append({"outcome": name, "era": era, **interaction_row(result, summers, factor, era)})
        for year in np.unique(frame.index.year):
            rest = fit(frame[frame.index.year != year], name, levels, c2=True)
            refit = interaction_row(rest, summers, factor, "linear")
            keep = result["years"] != year
            part = {"slopes": result["slopes"][keep], "years": result["years"][keep]}
            second = interaction_row(part, summers, factor, "linear")
            dropped.append({"outcome": name, "left_out": int(year), **refit, "second_stage_only_mw": second["x_obs_mw"]})
    return pd.DataFrame(rows), pd.DataFrame(dropped), factor


def pooled_design(rows, interaction, c2):
    hc = rows["H1"].to_numpy(dtype=float) - config.R1_CENTRE_C
    dry = rows["D1"].to_numpy(dtype=float)
    year = rows["year_centred"].to_numpy(dtype=float)
    blocks = [np.ones(len(rows)), dry, spline(rows["H1"], config.R1_SPLINE_DF), hc * year, calendar_columns(rows, "common"), year, rows["henry_hub_usd_mmbtu"].to_numpy(dtype=float)]
    if interaction:
        blocks.append(hc * dry)
    x = np.column_stack(blocks)
    column = x.shape[1] - 1
    if c2:
        x = append_identified(x, heat_controls(rows))[0]
    target = np.zeros(x.shape[1])
    target[1] = 1.0
    if interaction:
        target[column] = hc.mean()
    return x, target


def dryness_effect(rows, outcome, size, interaction, c2):
    x, target = pooled_design(rows, interaction, c2)
    return float(size * target @ coefficient_map(x) @ rows[outcome].to_numpy(dtype=float))


def dryness_tables(frame, levels):
    size = levels["D1"][1] - levels["D1"][0]
    years = np.unique(frame.index.year)
    rows, dropped = [], []
    for name in DRYNESS_OUTCOMES:
        data = frame[frame[name].notna()]
        for label, interaction, c2 in (("main", False, False), ("with heat by dryness", True, False), ("main, C2", False, True), ("with heat by dryness, C2", True, True)):
            full = dryness_effect(data, name, size, interaction, c2)
            left = np.array([dryness_effect(data[data.index.year != y], name, size, interaction, c2) for y in years])
            count = len(left)
            error = float(np.sqrt((count - 1) / count * ((left - left.mean()) ** 2).sum()))
            low, high = t_interval(full, error, count - 1)
            rows.append({"outcome": name, "model": label, "effect": full, "jackknife_se": error, "low": float(low), "high": float(high), "t_df": count - 1})
            dropped += [{"outcome": name, "model": label, "left_out": int(y), "effect": value} for y, value in zip(years, left)]
    return pd.DataFrame(rows), pd.DataFrame(dropped)


def week_blocks(index):
    start = pd.to_datetime(pd.Series(index.year, index=index).astype(str) + f"-{config.SEASON_MONTHS[0]:02d}-01")
    return ((index - pd.DatetimeIndex(start)).days // config.R1_BLOCK_DAYS).to_numpy()


def block_rows(index):
    years = index.year.to_numpy()
    weeks = week_blocks(index)
    return [[np.flatnonzero((years == y) & (weeks == w)) for w in np.unique(weeks[years == y])] for y in np.unique(years)]


def bootstrap(x, target, y, index, draws, seed=config.SEED_RESAMPLING):
    rng = np.random.default_rng(seed)
    summers = block_rows(index)
    scaled, scale = unit_columns(x)
    goal = target / scale
    out = np.empty((draws, target.shape[0], y.shape[1]))
    for i in range(draws):
        rows = np.concatenate([blocks[j] for blocks in summers for j in rng.integers(0, len(blocks), len(blocks))])
        out[i] = goal @ np.linalg.lstsq(scaled[rows], y[rows], rcond=RANK_TOLERANCE)[0]
    return out


def pooled_heat_design(rows, levels):
    centre, hot = levels["H1"]
    years = rows.index.year.to_numpy()
    knots = quantile_knots(rows["H1"], config.R1_SPLINE_DF)
    inside = (years[:, None] == np.unique(years)).astype(float)
    x = np.column_stack([inside, natural_spline(rows["H1"], knots), calendar_columns(rows, "common")])
    x, _ = append_identified(x, shared_columns(rows))
    ends = natural_spline([centre, hot], knots)
    target = np.zeros((1, x.shape[1]))
    target[0, inside.shape[1] : inside.shape[1] + ends.shape[1]] = ends[1] - ends[0]
    return x, target


def hour_table(frame, hours, levels, draws=config.R1_BOOTSTRAP_DRAWS, years=config.R1_HOUR_YEARS):
    rows = frame[frame.index.year.isin(years)]
    part = hours[hours["hour"].isin(config.R1_HOURS)]
    wide = part.pivot(index="date", columns="hour", values=list(SOURCES)).reindex(rows.index)
    keep = wide.notna().all(axis=1).to_numpy()
    rows, wide = rows[keep], wide[keep]
    x, target = pooled_heat_design(rows, levels)
    y = wide.to_numpy(dtype=float)
    estimate = (target @ coefficient_map(x) @ y)[0]
    low, high = np.quantile(bootstrap(x, target, y, rows.index, draws)[:, 0, :], [0.025, 0.975], axis=0)
    return pd.DataFrame(
        {
            "source": wide.columns.get_level_values(0),
            "hour": wide.columns.get_level_values(1),
            "days": len(rows),
            "contrast_mw": estimate,
            "low": low,
            "high": high,
        }
    )


def robustness_variants(frame, hours):
    late = {name: hour_mean(hours, source, config.R1_LATE_HOURS, frame.index) for source, name in SOURCES.items()}
    late_frame = frame.assign(**late)
    battery = frame[frame.index.year >= config.R1_BATTERY_YEARS[0]]
    last = frame.index.year.max()
    return (
        ("base", frame, {}, "MW", ROBUST_OUTCOMES),
        ("night minimum H2", frame, {"measure": "H2"}, "MW", ROBUST_OUTCOMES),
        ("three-day mean of H1", frame, {"measure": "H1_mean3"}, "MW", ROBUST_OUTCOMES),
        ("season spline by summer, 5 df", frame, {"season": "summer"}, "MW", ROBUST_OUTCOMES),
        ("hours 18 to 20", late_frame, {}, "MW", ROBUST_OUTCOMES),
        (f"base, 2021 to {last}", battery, {}, "MW", ("O6",)),
        (f"share of mean evening discharge, 2021 to {last}", battery, {}, "share", ("O6",)),
    )


def over_mean_discharge(data, names):
    discharge = data.groupby(data.index.year)["O6"].transform("mean")
    return data.assign(**{name: data[name] / discharge for name in names})


def robustness_tables(frame, hours, levels):
    rows, detail = [], []
    for label, data, options, unit, names in robustness_variants(frame, hours):
        data = over_mean_discharge(data, names) if unit == "share" else data
        centre, hot = levels[options.get("measure", "H1")]
        summers = summer_table(data)
        for name in names:
            result = fit(data, name, levels, **options)
            years = result["years"]
            change = change_interval(result, summers, int(years[-1] - years[0]) * (hot - centre))
            mean = mean_interval(result["contrasts"])
            rows.append(
                {
                    "variant": label,
                    "outcome": name,
                    "unit": unit,
                    "heat_from_c": centre,
                    "heat_to_c": hot,
                    "mean_contrast": mean["mean"],
                    "mean_low": mean["low"],
                    "mean_high": mean["high"],
                    "change_first_to_last": change["change"],
                    "change_low": change["low"],
                    "change_high": change["high"],
                    "summers": mean["summers"],
                }
            )
            detail += [{"variant": label, "outcome": name, "unit": unit, "year": int(y), "contrast": c} for y, c in zip(years, result["contrasts"])]
    return pd.DataFrame(rows), pd.DataFrame(detail)


def common_fit(data, levels, options):
    rows = data[data[list(NEED_PARTS)].notna().all(axis=1)]
    stage = first_stage(rows, levels, **options)
    values = stage["contrast"] @ coefficient_map(stage["x"]) @ rows[list(NEED_PARTS)].to_numpy(dtype=float)
    return pd.DataFrame(values, index=stage["years"], columns=NEED_PARTS), rows


def separate_fits(frame, levels):
    rows = frame[frame[list(NEED_PARTS)].notna().all(axis=1)]
    found = {}
    for year, part in rows.groupby(rows.index.year):
        x, target = pooled_heat_design(part, levels)
        found[int(year)] = (target @ coefficient_map(x) @ part[list(NEED_PARTS)].to_numpy(dtype=float))[0]
    return pd.DataFrame.from_dict(found, orient="index", columns=list(NEED_PARTS)), rows


def claim_passes(outcome, mean, ratio, unit):
    if outcome == "O2":
        return "gas covers the extra need", ratio >= config.F1_MIN_RATIO
    if outcome == "O5" or unit != "MW":
        return "", None
    if outcome == "O4":
        return "imports do not help", mean <= config.SESOI_MW
    return "the battery response is small", abs(mean) <= config.SESOI_MW


def need_robustness(frame, hours, levels):
    fits = []
    for label, data, options, unit, _ in robustness_variants(frame, hours):
        data = data.assign(O5=data[list(LEVEL_OUTCOMES)].sum(axis=1, skipna=False))
        data = over_mean_discharge(data, NEED_PARTS) if unit == "share" else data
        fits.append((label, unit, *common_fit(data, levels, options)))
    fits.append(("separate model for each summer", "MW", *separate_fits(frame, levels)))
    rows, detail = [], []
    for label, unit, values, days in fits:
        gap = (values["O5"] - values[list(LEVEL_OUTCOMES)].sum(axis=1)).abs().max()
        if gap > IDENTITY_LIMIT_MW:
            raise ValueError(f"need is not the sum of its parts in {label}: {gap}")
        ratio = values["O2"].mean() / values["O5"].mean()
        hot = (days["H1"] >= config.R1_HOT_C).groupby(days.index.year).sum()
        for name in NEED_PARTS:
            spread = mean_interval(values[name].to_numpy())
            claim, passed = claim_passes(name, spread["mean"], ratio, unit)
            verdict = "" if passed is None else ("pass" if passed else "fail")
            rows.append({"variant": label, "outcome": name, "mean": spread["mean"], "low": spread["low"], "high": spread["high"], "ratio": ratio, "pass": verdict, "claim": claim, "unit": unit, "days": len(days), "summers": spread["summers"], "t_df": spread["t_df"]})
            detail += [{"variant": label, "outcome": name, "unit": unit, "year": int(year), "contrast": value, "days": int((days.index.year == year).sum()), "hot_days": int(hot[year])} for year, value in values[name].items()]
    return pd.DataFrame(rows), pd.DataFrame(detail)


def autoregressive(shape, sd, rho, rng):
    out = rng.standard_normal(shape)
    for t in range(1, shape[0]):
        out[t] = rho * out[t - 1] + np.sqrt(1 - rho**2) * out[t]
    return sd * out


def known_answer(frame, levels, replicates=KNOWN_REPLICATES, seed=config.SEED_RESAMPLING):
    summers = summer_table(frame)
    stage = first_stage(frame, levels, c2=True)
    weights = stage["slope"] @ coefficient_map(stage["x"])
    hc = frame["H1"].to_numpy(dtype=float) - config.R1_CENTRE_C
    groups = np.searchsorted(stage["years"], frame.index.year)
    curve = 40.0 * np.clip(hc, 0, None) ** 2 / 10.0
    fixed = natural_spline(frame["H1"], quantile_knots(frame["H1"], config.R1_SPLINE_DF))[:, 1:] @ np.array([900.0, -700.0, 400.0])
    calendar = 300.0 * (frame["day_of_week"].to_numpy() >= 5) - 200.0 * frame["ca_holiday"].to_numpy() + 50.0 * frame["henry_hub_usd_mmbtu"].to_numpy()
    planted = KNOWN_SLOPE + KNOWN_INTERACTION * summers["dryness"].to_numpy() + KNOWN_DRIFT * summers["year"].to_numpy()
    clean = 8000.0 + 100.0 * groups + planted[groups] * hc + fixed + calendar
    slopes = weights @ clean
    beta, _, _ = second_stage(slopes, stage["years"], summers)
    exact = {
        "case": "no noise",
        "replicates": 1,
        "largest_slope_error": float(np.abs(slopes - planted).max()),
        "g_planted": KNOWN_INTERACTION,
        "g_recovered": float(beta[1]),
        "drift_planted": KNOWN_DRIFT,
        "drift_recovered": float(beta[2]),
        "g_coverage": np.nan,
    }
    rng = np.random.default_rng(seed)
    count = len(planted)
    noise = np.concatenate([autoregressive((int((groups == g).sum()), replicates), KNOWN_NOISE_SD, KNOWN_NOISE_AR, rng) for g in range(count)])
    spread = KNOWN_SPREAD * rng.standard_normal((count, replicates))
    rows = [exact]
    daily = KNOWN_SLOPE + KNOWN_INTERACTION * frame["D1"].to_numpy() + KNOWN_DRIFT * frame["year_centred"].to_numpy()
    for label, slope, bend in (("noise, interaction with the summer mean", planted[groups], fixed), ("noise, interaction with daily dryness", daily, fixed), ("noise, quadratic heat curve outside the spline", planted[groups], curve)):
        signal = 8000.0 + 100.0 * groups + slope * hc + bend + calendar
        sample = signal[:, None] + spread[groups] * hc[:, None] + noise
        found = weights @ sample
        beta, error, df = second_stage(found, stage["years"], summers)
        low, high = t_interval(beta[1], error[1], df)
        rows.append(
            {
                "case": label,
                "replicates": replicates,
                "largest_slope_error": float(np.abs((found - spread).mean(axis=1) - planted).max()),
                "g_planted": KNOWN_INTERACTION,
                "g_recovered": float(beta[1].mean()),
                "drift_planted": KNOWN_DRIFT,
                "drift_recovered": float(beta[2].mean()),
                "g_coverage": float(((low <= KNOWN_INTERACTION) & (KNOWN_INTERACTION <= high)).mean()),
            }
        )
    return pd.DataFrame(rows)


def figure_table(frame, levels, draws=config.R1_BOOTSTRAP_DRAWS):
    names = list(SOURCES.values())
    rows = frame[frame[names].notna().all(axis=1)]
    stage = first_stage(rows, levels)
    y = rows[names].to_numpy(dtype=float)
    estimate = stage["contrast"] @ coefficient_map(stage["x"]) @ y
    low, high = np.quantile(bootstrap(stage["x"], stage["contrast"], y, rows.index, draws), [0.025, 0.975], axis=0)
    levels_table = level_table(frame)
    typical = levels_table[levels_table["days"] == "typical"].set_index(["outcome", "year"])["mean_mw"]
    return pd.DataFrame(
        [
            {"source": source, "year": int(year), "typical_evening_mw": typical[(name, year)], "contrast_mw": estimate[i, j], "low": low[i, j], "high": high[i, j]}
            for j, (source, name) in enumerate(SOURCES.items())
            for i, year in enumerate(stage["years"])
        ]
    )


def checks(frame, hours):
    out = {}
    for source, name in SOURCES.items():
        rebuilt = hour_mean(hours, source, range(config.EVENING_START_HOUR, config.EVENING_END_HOUR + 1), frame.index)
        out[f"{name}_hourly_gap_mw"] = float((rebuilt - frame[name]).abs().max())
    out["O5_identity_gap_mw"] = float((frame["O5"] - frame[list(LEVEL_OUTCOMES)].sum(axis=1, skipna=False)).abs().max())
    if max(out.values()) > HOURLY_TOLERANCE_MW:
        raise ValueError(f"the hourly tables do not rebuild the daily outcomes: {out}")
    return out


def run(progress=lambda message: None):
    climate = load_climate()
    levels = baseline(climate)
    frame = load_frame(climate)
    hours = load_hours()
    info = {"levels": levels, "checks": checks(frame, hours), "days": len(frame)}
    tables = {}
    tables["t1_summers"], tables["t1_mean"], tables["t2_change"] = heat_tables(frame, levels)
    tables["t3_levels"] = level_table(frame)
    progress("T1 to T3 done")
    tables["t4_interaction"], tables["t4_leave_one_out"], info["factor"] = interaction_tables(frame, levels)
    tables["t5_dryness"], tables["t5_leave_one_out"] = dryness_tables(frame, levels)
    progress("T4 and T5 done")
    tables["t6_hours"] = hour_table(frame, hours, levels)
    tables["t7_robustness"], tables["t7_summers"] = robustness_tables(frame, hours, levels)
    progress("T6 and T7 done")
    tables["t8_known_answer"] = known_answer(frame, levels)
    tables["f1_data"] = figure_table(frame, levels)
    progress("T8 and figure data done")
    info["absorbed_c0"] = first_stage(frame, levels)["absorbed"]
    info["absorbed_c2"] = first_stage(frame, levels, c2=True)["absorbed"]
    return tables, info
