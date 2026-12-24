import numpy as np
import pandas as pd

from componergy.daily import config
from componergy.daily.data import controls
from componergy.daily.models import inference

REPLICATES = 5000
OTHER_REPLICATES = 2000
BOOTSTRAP_DRAWS = 999
ORDERS = 1999
BLOCK_LENGTH = 14
DF = 4
MULTIPLIERS = (-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0)
EXTENSIONS = ((3.0, 4.0), (6.0, 8.0))
POWER_TARGET = 0.8
SIZE_RANGE = (0.03, 0.07)
COVERAGE_FLOOR = 0.93
TIE_MARGIN = 0.01
CONTROL_COLUMNS = ("day_of_week", "ca_holiday", "day_of_year", "year_centred", "henry_hub_usd_mmbtu")
METHODS = ("I-4", "I-1", "I-2 (G-1)", "I-2 (BM df)", "I-3", "I-6", "I-5")
NO_DRIFT = " no drift"
INFORMATION = tuple(m + NO_DRIFT for m in METHODS[:4])
BASE = {"tau": config.S3A_TAU, "drift": config.S3A_DRIFT, "step": 0.0, "blocks": False, "heavy": False, "variance": False, "influential": False, "ar": 0.0}
SCENARIOS = {
    "B0": {},
    "T1": {"tau": config.S3A_TAU / 2},
    "T2": {"tau": config.S3A_TAU * 2},
    "E0": {"drift": 0.0},
    "E1": {"drift": 0.0, "step": config.S3A_SLOPE_STEP},
    "E2": {"drift": 0.0, "step": -config.S3A_SLOPE_STEP},
    "R1": {"blocks": True},
    "H1s": {"heavy": True},
    "V1": {"variance": True},
    "I1": {"influential": True},
    "A1s": {"ar": 0.5},
    "W1": {"tau": config.S3A_TAU * 2, "drift": 0.0, "step": config.S3A_SLOPE_STEP},
}
EFFECT_SCENARIOS = ("B0", "T1", "T2", "E1", "E2", "I1")
MDE_SCENARIOS = ("B0", "T1", "T2")
LONG_SCENARIOS = ("B0", "E1", "E2")
EXCLUDED = ("W1",)


def load_climate():
    frame = pd.read_csv(config.INDICES_DAILY_PATH, usecols=["date", "H1", "D1"], parse_dates=["date"])
    return frame.set_index("date").sort_index()


def climate_constants(climate):
    years = climate.index.year
    inside = (years >= config.BASELINE_START_YEAR) & (years <= config.BASELINE_END_YEAR) & config.season_mask(climate.index)
    heat = climate.loc[inside, "H1"].dropna()
    dry = climate.loc[inside, "D1"].dropna()
    levels = [config.CENTER_PCT, config.TYPICAL_LOW_PCT, config.TYPICAL_HIGH_PCT, config.HEAT_REF_PCT]
    median, p25, p75, p95 = np.quantile(heat, levels)
    d50, d90 = np.quantile(dry, [config.CENTER_PCT, config.DRYNESS_REF_PCT])
    return {"median": float(median), "p25": float(p25), "p75": float(p75), "p95": float(p95), "d50": float(d50), "d90": float(d90)}


def contrast_factor(heat, constants):
    hc = heat - constants["median"]
    hot = heat >= constants["p95"]
    typical = (heat >= constants["p25"]) & (heat <= constants["p75"])
    return float((constants["d90"] - constants["d50"]) * (hc[hot].mean() - hc[typical].mean()))


def load_controls(days):
    stored = pd.read_csv(config.CONTROLS_DAILY_PATH, usecols=["date", *CONTROL_COLUMNS], parse_dates=["date"]).set_index("date")
    rebuilt = 0
    if days[0] < stored.index.min():
        prices = controls.read_prices(config.DATA_PROCESSED / "henry_hub_daily.csv")
        early = controls.build_controls(prices, pd.date_range(days[0], stored.index.min() - pd.Timedelta(days=1), freq="D"))
        early = early.assign(date=pd.to_datetime(early["date"])).set_index("date")[list(CONTROL_COLUMNS)]
        rebuilt = int(np.isin(days, early.index).sum())
        stored = pd.concat([early, stored])
    out = stored.reindex(days)
    if out.isna().any().any():
        raise ValueError("a sample day has no control value")
    return out, rebuilt


def load_pool():
    with np.load(config.S3A_POOL_PATH, allow_pickle=False) as stored:
        series = [stored[f"pool_{i}"] for i in range(sum(name.startswith("pool_") for name in stored.files))]
        out = {name: stored[name] for name in ("curve", "curve_coefficients", "heat_knots", "season_knots")}
    out["series"] = [values[np.isfinite(values)] for values in series]
    return out


def season_days(years):
    days = pd.date_range(f"{years[0]}-01-01", f"{years[-1]}-12-31", freq="D")
    return days[config.season_mask(days)]


def curve_values(table, pool):
    weekday = table["day_of_week"].to_numpy()
    x = np.column_stack(
        [
            np.ones(len(table)),
            inference.natural_basis(table["H1"], pool["heat_knots"]),
            np.column_stack([(weekday == d).astype(float) for d in range(1, 7)]),
            table["ca_holiday"].to_numpy(dtype=float),
            inference.natural_basis(table["day_of_year"], pool["season_knots"]),
        ]
    )
    return x @ pool["curve_coefficients"]


def load_data(years, pool):
    climate = load_climate()
    constants = climate_constants(climate)
    days = season_days(years)
    values = climate.reindex(days)
    if values[["H1", "D1"]].isna().any().any():
        raise ValueError("a sample day has no heat or dryness value")
    control, rebuilt = load_controls(days)
    table = control.assign(H1=values["H1"].to_numpy(), D=values["D1"].to_numpy())
    heat = table["H1"].to_numpy(dtype=float)
    weekday = table["day_of_week"].to_numpy()
    labels = np.array(years)
    data = {
        "constants": constants,
        "rebuilt_control_days": rebuilt,
        "years": labels,
        "groups": np.searchsorted(labels, days.year),
        "heat": heat,
        "hc": heat - constants["median"],
        "d": table["D"].to_numpy(dtype=float),
        "year": table["year_centred"].to_numpy(dtype=float),
        "summer_year": np.array([table.loc[days.year == y, "year_centred"].iloc[0] for y in years], dtype=float),
        "weekday": np.column_stack([(weekday == d).astype(float) for d in range(1, 7)]),
        "holiday": table["ca_holiday"].to_numpy(dtype=float),
        "henry_hub": table["henry_hub_usd_mmbtu"].to_numpy(dtype=float),
        "heat_basis": inference.natural_basis(heat, inference.spline_knots(heat, DF)),
        "season_basis": inference.natural_basis(table["day_of_year"], inference.spline_knots(table["day_of_year"], DF)),
        "curve": pool["curve"] if tuple(years) == config.S3A_YEARS else curve_values(table, pool),
    }
    data["z"] = data["hc"] * data["d"]
    return data


def pooled_design(data, drift=True, step=False):
    n = len(data["hc"])
    blocks = [np.ones(n), data["heat_basis"], data["d"], data["z"]]
    column = 1 + data["heat_basis"].shape[1] + 1
    if drift:
        blocks.append(data["hc"] * data["year"])
    blocks += [data["weekday"], data["holiday"], data["season_basis"], data["year"], data["henry_hub"]]
    if step:
        after = (data["years"][data["groups"]] >= config.S3A_SOURCE_STEP_YEAR).astype(float)
        blocks += [after, data["hc"] * after]
    return np.column_stack(blocks), column


def two_stage_slopes(data):
    fixed = np.column_stack([data["heat_basis"][:, 1:], data["weekday"], data["holiday"], data["season_basis"]])
    optional = {"linear year": data["year"], "D": data["d"], "Henry Hub": data["henry_hub"]}
    return inference.first_stage(data["groups"], data["hc"], fixed, optional)


def second_design(data, drift=True, step=False):
    means = np.array([data["d"][data["groups"] == g].mean() for g in range(len(data["years"]))])
    blocks = [np.ones(len(means)), means]
    if drift:
        blocks.append(data["summer_year"])
    if step:
        blocks.append((data["years"] >= config.S3A_SOURCE_STEP_YEAR).astype(float))
    return np.column_stack(blocks)


def make_draws(pool, summers, days, replicates, seed=config.SEED_RESAMPLING):
    streams = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(8)]
    normal_u, normal_a, heavy, series, block, influence, weights, orders = streams
    lengths = np.array([len(v) for v in pool["series"]])
    shape = (replicates, summers)
    chosen = series.integers(0, len(lengths), size=shape)
    shifts = np.floor(series.random(shape) * lengths[chosen]).astype(int)
    size = (replicates, summers, days)
    return {
        "u": normal_u.standard_normal(shape),
        "a": normal_a.standard_normal(shape),
        "heavy_u": heavy.standard_t(4, size=shape) / np.sqrt(2.0),
        "heavy_a": heavy.standard_t(4, size=shape) / np.sqrt(2.0),
        "series": chosen,
        "shift": shifts,
        "new": block.random(size) < 1.0 / BLOCK_LENGTH,
        "block_series": block.integers(0, len(lengths), size=size, dtype=np.int16),
        "block_start": block.random(size),
        "influential": influence.integers(0, summers, size=replicates),
        "sign": influence.choice([-1.0, 1.0], size=replicates),
        "webb": inference.webb_weights(BOOTSTRAP_DRAWS, summers, weights),
        "orders": inference.reorderings(ORDERS, summers, orders),
    }


def pool_table(pool):
    lengths = np.array([len(v) for v in pool["series"]])
    table = np.zeros((len(lengths), lengths.max()))
    for i, values in enumerate(pool["series"]):
        table[i, : len(values)] = values
    return table, lengths


def summer_residuals(pool, draws, days):
    table, lengths = pool_table(pool)
    chosen = draws["series"][:, :, None]
    position = (draws["shift"][:, :, None] + np.arange(days)) % lengths[chosen]
    return table[chosen, position]


def block_residuals(pool, draws, days):
    table, lengths = pool_table(pool)
    out = np.empty(draws["new"].shape)
    series = draws["block_series"][:, :, 0].astype(int)
    position = np.zeros_like(series)
    for t in range(days):
        new = draws["new"][:, :, t] | (t == 0)
        series = np.where(new, draws["block_series"][:, :, t], series)
        fresh = np.floor(draws["block_start"][:, :, t] * lengths[series]).astype(int)
        position = np.where(new, fresh, (position + 1) % lengths[series])
        out[:, :, t] = table[series, position]
    return out


def variance_factor(heat):
    factor = 0.8 + 0.5 * (heat - heat.min()) / (heat.max() - heat.min())
    return factor / np.sqrt((factor**2).mean())


def slope_effects(scenario, draws):
    u = (draws["heavy_u"] if scenario["heavy"] else draws["u"]).copy()
    rho = scenario["ar"]
    if rho:
        for y in range(1, u.shape[1]):
            u[:, y] = rho * u[:, y - 1] + np.sqrt(1 - rho**2) * u[:, y]
    u *= scenario["tau"]
    if scenario["influential"]:
        u[np.arange(len(u)), draws["influential"]] += 3 * scenario["tau"] * draws["sign"]
    return u


def make_noise(data, pool, draws, name, cache=None):
    scenario = {**BASE, **SCENARIOS[name]}
    summers = len(data["years"])
    days = len(data["hc"]) // summers
    cache = {} if cache is None else cache
    kind = "blocks" if scenario["blocks"] else "summers"
    if kind not in cache:
        maker = block_residuals if scenario["blocks"] else summer_residuals
        cache[kind] = maker(pool, draws, days).reshape(len(draws["u"]), -1).T
    e = cache[kind]
    if scenario["variance"]:
        e = e * variance_factor(data["heat"])[:, None]
    groups = data["groups"]
    level = config.S3A_LEVEL_SD * (draws["heavy_a"] if scenario["heavy"] else draws["a"])
    step = scenario["step"] * (data["years"][groups] >= config.S3A_SLOPE_STEP_YEAR)
    mean = data["curve"] + data["hc"] * (scenario["drift"] * data["year"] + step)
    out = data["hc"][:, None] * slope_effects(scenario, draws).T[groups]
    out += level.T[groups]
    out += e
    out += mean[:, None]
    return out


def sandwich_and_two_stage(data, slopes, noise, grid, long=False):
    x, column = pooled_design(data, step=long)
    out = inference.sandwich_methods(x, column, data["groups"], noise, grid)
    out["I-4"] = inference.second_stage(slopes, second_design(data, step=long), noise, data["z"], grid)
    return out


def evaluate(data, slopes, draws, noise, grid):
    groups = data["groups"]
    out = sandwich_and_two_stage(data, slopes, noise, grid)
    x, column = pooled_design(data)
    out["I-3"] = inference.wild_bootstrap(x, column, groups, noise, draws["webb"], grid)
    number = len(draws["orders"])
    for method, year in (("I-5", None), ("I-6", data["summer_year"])):
        alternatives = (data["hc"] * d for d in inference.permuted_d(data["d"], draws["orders"], year))
        out[method] = inference.permutation(x, column, groups, alternatives, number, noise, grid)
    x, column = pooled_design(data, drift=False)
    for method, values in inference.sandwich_methods(x, column, groups, noise, grid).items():
        out[method + NO_DRIFT] = values
    out["I-4" + NO_DRIFT] = inference.second_stage(slopes, second_design(data, drift=False), noise, data["z"], grid)
    return out


def summarise(values, g, factor, count):
    lo, hi = factor * values["lo"][:count], factor * values["hi"][:count]
    estimate, drop = factor * values["estimate"][:count], factor * values["drop"][:count]
    truth = factor * g
    finite = np.isfinite(lo) & np.isfinite(hi)
    above, below = lo > 0, hi < 0
    inside = (lo >= -config.SESOI_MW) & (hi <= config.SESOI_MW)
    signed = above | below
    return {
        "replicates": len(lo),
        "rejection": values["reject"][:count].mean(),
        "coverage": values["cover"][:count].mean(),
        "half_width_mw": ((hi - lo)[finite] / 2).mean() if finite.any() else np.nan,
        "bias_mw": np.nanmean(estimate - truth),
        "rmse_mw": np.sqrt(np.nanmean((estimate - truth) ** 2)),
        "super_additive": above.mean(),
        "additive": (inside & ~signed).mean(),
        "sub_additive": below.mean(),
        "inconclusive": (~inside & ~signed).mean(),
        "smaller_than_sesoi": (inside & signed).mean(),
        "sign_flip": (np.sign(estimate) != np.sign(drop)).mean(),
        "failed": values["failed"][:count].mean(),
    }


def rows_for(results, name, multipliers, unit, factor):
    rows = []
    for method, by_effect in results.items():
        for m in multipliers:
            g = m * unit
            count = None if m == 0 else OTHER_REPLICATES
            rows.append({"method": method, "scenario": name, "g_multiple": m, **summarise(by_effect[g], g, factor, count)})
    return rows


def power_curve(table, method, scenario):
    rows = table[(table["method"] == method) & (table["scenario"] == scenario)]
    rows = rows.assign(size=rows["g_multiple"].abs())
    return rows.groupby("size")["rejection"].mean().sort_index()


def mde_multiple(curve):
    sizes, power = curve.index.to_numpy(dtype=float), curve.to_numpy(dtype=float)
    for i in range(1, len(sizes)):
        if power[i] >= POWER_TARGET:
            return float(np.interp(POWER_TARGET, power[i - 1 : i + 1], sizes[i - 1 : i + 1]))
    return np.nan


def mde_table(table):
    rows = []
    for method in (*METHODS, *INFORMATION):
        for scenario in MDE_SCENARIOS:
            curve = power_curve(table, method, scenario)
            if curve.empty:
                continue
            value = mde_multiple(curve)
            rows.append({"method": method, "scenario": scenario, "mde_mw": value * config.SESOI_MW, "largest_multiple_run": curve.index.max()})
    return pd.DataFrame(rows)


def failures(table, method):
    rows = table[(table["method"] == method) & ~table["scenario"].isin(EXCLUDED)]
    out = []
    for scenario, group in rows.groupby("scenario", sort=False):
        null = group.loc[group["g_multiple"] == 0].iloc[0]
        reasons = []
        if not SIZE_RANGE[0] <= null["rejection"] <= SIZE_RANGE[1]:
            reasons.append(f"size {100 * null['rejection']:.1f}")
        if group["coverage"].min() < COVERAGE_FLOOR:
            reasons.append(f"coverage {100 * group['coverage'].min():.1f}")
        if reasons:
            out.append(f"{scenario} ({', '.join(reasons)})")
    return out


def ladder(powers):
    left = {m: powers[m] for m in METHODS if m in powers}
    out = []
    while left:
        best = max(left.values())
        pick = next(m for m in METHODS if m in left and left[m] >= best - TIE_MARGIN - 1e-12)
        out.append(pick)
        del left[pick]
    return out


def qualification(table):
    rows = []
    for method in METHODS:
        failed = failures(table, method)
        power = power_curve(table, method, "B0").get(1.0, np.nan)
        rows.append({"method": method, "qualifies": not failed, "power_at_sesoi_b0": power, "fails": "; ".join(failed)})
    out = pd.DataFrame(rows)
    order = ladder({r["method"]: r["power_at_sesoi_b0"] for r in rows if r["qualifies"]})
    out["ladder_position"] = [order.index(m) + 1 if m in order else np.nan for m in out["method"]]
    return out


def run_main(pool, replicates, progress):
    data = load_data(config.S3A_YEARS, pool)
    constants = data["constants"]
    factor = contrast_factor(data["heat"], constants)
    if abs(factor - config.S3A_K) > config.S3A_K_TOLERANCE:
        raise ValueError(f"k is {factor:.4f}, expected {config.S3A_K}")
    unit = config.SESOI_MW / factor
    summers = len(data["years"])
    draws = make_draws(pool, summers, len(data["hc"]) // summers, replicates)
    slopes, kept, absorbed = two_stage_slopes(data)
    cache, rows = {}, []
    for name in SCENARIOS:
        multipliers = MULTIPLIERS if name in EFFECT_SCENARIOS else (0.0,)
        noise = make_noise(data, pool, draws, name, cache)
        results = evaluate(data, slopes, draws, noise, [m * unit for m in multipliers])
        added = rows_for(results, name, multipliers, unit, factor)
        if name in MDE_SCENARIOS:
            for extension in EXTENSIONS:
                table = pd.DataFrame(added)
                if not any(np.isnan(mde_multiple(power_curve(table, m, name))) for m in METHODS):
                    break
                extra = tuple(sorted([-m for m in extension] + list(extension)))
                results = evaluate(data, slopes, draws, noise, [m * unit for m in extra])
                added += rows_for(results, name, extra, unit, factor)
        rows += added
        progress(f"{name} done")
    info = {"constants": constants, "k": factor, "first_stage_kept": kept, "first_stage_absorbed": absorbed, "rebuilt_control_days": data["rebuilt_control_days"]}
    return pd.DataFrame(rows), info


def run_long(pool, replicates, factor, progress):
    data = load_data(config.S3A_LONG_YEARS, pool)
    unit = config.SESOI_MW / factor
    summers = len(data["years"])
    draws = make_draws(pool, summers, len(data["hc"]) // summers, replicates)
    slopes = two_stage_slopes(data)[0]
    cache, rows = {}, []
    for name in LONG_SCENARIOS:
        noise = make_noise(data, pool, draws, name, cache)
        results = sandwich_and_two_stage(data, slopes, noise, [m * unit for m in MULTIPLIERS], long=True)
        rows += rows_for(results, name, MULTIPLIERS, unit, factor)
        progress(f"long record {name} done")
    return pd.DataFrame(rows), {"rebuilt_control_days": data["rebuilt_control_days"]}


def run(replicates=REPLICATES, progress=lambda message: None):
    pool = load_pool()
    table, info = run_main(pool, replicates, progress)
    long, long_info = run_long(pool, replicates, info["k"], progress)
    info["long_record"] = long_info
    return {"results": table, "qualification": qualification(table), "mde": mde_table(table), "x1": long}, info
