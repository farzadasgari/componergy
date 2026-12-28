import json

import numpy as np
import pandas as pd
import xarray as xr

from componergy.daily import config
from componergy.daily.data import climate_source, eia860
from componergy.daily.models import main_results, simulate

STEADY = ("nuclear", "geothermal", "biomass", "biogas", "other")
NON_GAS = ("solar", "wind", "large_hydro", "small_hydro", *STEADY)
REPORTED_REST = ("natural_gas", "coal", "imports", "batteries")
SERIES = ("demand", "gas", *NON_GAS, *REPORTED_REST, "closure")
EVENING = tuple(range(config.EVENING_START_HOUR, config.EVENING_END_HOUR + 1))
VALID_OUTCOMES = ("O2", "O4", "O5", "O6")
BATTERY_MEASURES = ("discharge_mwh", "charging_mwh", "discharge_before_19_mwh", "discharge_from_19_mwh", "discharge_before_noon_mwh", "discharge_noon_to_19_mwh", "discharge_17_to_19_mwh", "largest_hour_mw")
LIMIT_MW = 1.0
PLANT_WORKBOOK = "2___Plant_Y2025.xlsx"
OPERATING_AREA = "CISO"


def read_hours(fuel_path, residual_path=None, demand_path=None):
    table = pd.read_csv(fuel_path)
    if residual_path is not None:
        table = table.merge(pd.read_csv(residual_path, usecols=["utc_time", "r_caiso_mw", "closure_caiso_mw"]), on="utc_time", validate="one_to_one")
        table = table.merge(pd.read_csv(demand_path, usecols=["utc_time", "demand_mw"]), on="utc_time", validate="one_to_one")
    start = main_results.local_start(table["utc_time"])
    out = table[[*NON_GAS, *REPORTED_REST]].assign(
        demand=table["demand_mw"],
        gas=table["r_caiso_mw"] - table["imports"] - table["batteries"],
        closure=table["closure_caiso_mw"],
        date=start.dt.normalize(),
        hour=start.dt.hour,
    )
    return out[out["date"].isin(main_results.season_days(config.V26_YEARS))]


def load_hours():
    first = read_hours(config.CAISO_HOURLY_PATH, config.CAISO_R_PATH, config.CAISO_DEMAND_PATH)
    return pd.concat([first, read_hours(config.V26_HOURLY_PATH)], ignore_index=True)


def wide_hours(hours, names=SERIES):
    wide = hours.pivot(index="date", columns="hour", values=list(names))
    return wide[wide.notna().all(axis=1)]


def level_targets(stage, rows, levels, measure="H1"):
    x, years = stage["x"], stage["years"]
    count = len(years)
    curve = natural_part(rows[measure], [levels[measure][0]])[0]
    fixed = 2 * count + len(curve)
    typical = np.zeros((count, x.shape[1]))
    typical[:, :count] = np.eye(count)
    typical[:, 2 * count : fixed] = curve
    typical[:, fixed:] = [x[rows.index.year == year, fixed:].mean(axis=0) for year in years]
    return typical, typical + stage["contrast"]


def natural_part(heat, points):
    knots = main_results.quantile_knots(heat, config.R1_SPLINE_DF)
    return main_results.natural_spline(points, knots)[:, 1:]


def interval_columns(drawn):
    return np.quantile(drawn, [0.025, 0.975], axis=0)


def fitted_levels(frame, name, levels, draws=config.R1_BOOTSTRAP_DRAWS):
    rows = frame[frame[name].notna()]
    stage = main_results.first_stage(rows, levels)
    typical, hot = level_targets(stage, rows, levels)
    y = rows[name].to_numpy(dtype=float)[:, None]
    count = len(typical)
    target = np.vstack([typical, hot])
    value = (target @ main_results.coefficient_map(stage["x"]) @ y)[:, 0]
    drawn = main_results.bootstrap(stage["x"], target, y, rows.index, draws)[:, :, 0]
    parts = {
        "typical_mw": (value[:count], drawn[:, :count]),
        "hot_mw": (value[count:], drawn[:, count:]),
        "contrast_mw": (value[count:] - value[:count], drawn[:, count:] - drawn[:, :count]),
        "hot_over_typical": (value[count:] / value[:count], drawn[:, count:] / drawn[:, :count]),
    }
    table = pd.DataFrame({"outcome": name, "year": stage["years"]})
    for label, (estimate, sample) in parts.items():
        low, high = interval_columns(sample)
        table[label], table[f"{label}_low"], table[f"{label}_high"] = estimate, low, high
    return table


def level_numbers(frame, levels, draws=config.R1_BOOTSTRAP_DRAWS):
    return pd.concat([fitted_levels(frame, name, levels, draws) for name in main_results.LEVEL_OUTCOMES], ignore_index=True)


def day_states(frame):
    return {"typical": frame["H1"].between(*config.R1_TYPICAL_C), "hot": frame["H1"] >= config.R1_HOT_C}


def plain_means(frame):
    rows = []
    for state, chosen in day_states(frame).items():
        for name in main_results.LEVEL_OUTCOMES:
            values = frame.loc[chosen, name].dropna()
            grouped = values.groupby(values.index.year)
            rows += [{"outcome": name, "year": int(y), "days_kind": state, "days": int(n), "mean_mw": m} for y, n, m in zip(grouped.size().index, grouped.size(), grouped.mean())]
    table = pd.DataFrame(rows).pivot(index=["outcome", "year"], columns="days_kind", values=["days", "mean_mw"])
    table.columns = [f"{kind}_{what}" for what, kind in table.columns]
    table = table.reset_index()
    return table.assign(typical_days=table["typical_days"].astype(int), hot_days=table["hot_days"].astype(int), hot_over_typical=table["hot_mean_mw"] / table["typical_mean_mw"])


def need_split(frame, hours, levels):
    names = ("demand", *NON_GAS)
    evening = pd.DataFrame({name: main_results.hour_mean(hours, name, EVENING, frame.index) for name in names})
    rows = frame[frame["O5"].notna()]
    evening = evening.loc[rows.index]
    if evening.isna().any().any():
        raise ValueError("an evening with a need value has a missing source")
    stage = main_results.first_stage(rows, levels)
    y = np.column_stack([rows["O5"], evening["demand"], -evening[list(NON_GAS)]])
    value = stage["contrast"] @ main_results.coefficient_map(stage["x"]) @ y
    table = pd.DataFrame(value, columns=["need", *names], index=stage["years"])
    table["sum_of_parts"] = table[list(names)].sum(axis=1)
    table["gap"] = table["need"] - table["sum_of_parts"]
    if table["gap"].abs().max() > LIMIT_MW:
        raise ValueError("the parts do not sum to the need")
    out = table.rename_axis("part", axis=1).T
    out.columns = [str(year) for year in out.columns]
    summary = pd.DataFrame([main_results.mean_interval(table[name].to_numpy()) for name in table.columns], index=table.columns)
    return out.join(summary[["mean", "low", "high"]]).rename_axis("part").reset_index()


def battery_days(hours):
    wide = wide_hours(hours, ("batteries",))["batteries"]
    out = wide.clip(lower=0)
    early = out.columns < config.P1_LATE_START_HOUR
    return pd.DataFrame(
        {
            "discharge_mwh": out.sum(axis=1),
            "charging_mwh": -wide.clip(upper=0).sum(axis=1),
            "discharge_before_19_mwh": out.loc[:, early].sum(axis=1),
            "discharge_from_19_mwh": out.loc[:, ~early].sum(axis=1),
            "discharge_before_noon_mwh": out.loc[:, out.columns < 12].sum(axis=1),
            "discharge_noon_to_19_mwh": out.loc[:, early & (out.columns >= 12)].sum(axis=1),
            "discharge_17_to_19_mwh": out.loc[:, early & (out.columns >= config.EVENING_START_HOUR)].sum(axis=1),
            "largest_hour_mw": wide.max(axis=1),
        }
    )


def summer_contrasts(frame, names, levels, draws=config.R1_BOOTSTRAP_DRAWS):
    rows = frame[frame[list(names)].notna().all(axis=1)]
    stage = main_results.first_stage(rows, levels)
    y = rows[list(names)].to_numpy(dtype=float)
    value = stage["contrast"] @ main_results.coefficient_map(stage["x"]) @ y
    low, high = interval_columns(main_results.bootstrap(stage["x"], stage["contrast"], y, rows.index, draws))
    return rows, stage["years"], value, low, high


def battery_numbers(frame, hours, levels, draws=config.R1_BOOTSTRAP_DRAWS):
    full = frame.join(battery_days(hours))
    chosen = full[full.index.year.isin(config.P1_BATTERY_YEARS)]
    rows, years, value, low, high = summer_contrasts(chosen, BATTERY_MEASURES, levels, draws)
    wider = summer_contrasts(full, BATTERY_MEASURES, levels, 2)
    same = np.isin(wider[1], years)
    typical = day_states(rows)["typical"]
    table, ratios = [], []
    for j, name in enumerate(BATTERY_MEASURES):
        base = rows.loc[typical, name].groupby(rows.index[typical].year).mean()
        for i, year in enumerate(years):
            table.append({"measure": name, "year": str(year), "contrast": value[i, j], "low": low[i, j], "high": high[i, j], "typical_day_mean": base[year], "contrast_share": value[i, j] / base[year], "contrast_fit_2018_2026": wider[2][same][i, j]})
        for label, first in (("mean 2021-2026", years[0]), ("mean 2024-2026", 2024)):
            keep = years >= first
            spread = main_results.mean_interval(value[keep, j])
            table.append({"measure": name, "year": label, "contrast": spread["mean"], "low": spread["low"], "high": spread["high"], "typical_day_mean": base[years[keep]].mean(), "contrast_share": spread["mean"] / base[years[keep]].mean(), "contrast_fit_2018_2026": wider[2][same][keep, j].mean()})
    states = day_states(rows)
    for year in years:
        inside = rows.index.year == year
        total = rows.loc[inside, "discharge_mwh"]
        peak = rows.loc[inside, "largest_hour_mw"]
        top, high_peak = total.quantile(0.95), peak.quantile(0.95)
        ratios.append(
            {
                "year": int(year),
                "days": len(total),
                "mean_discharge_mwh": total.mean(),
                "p95_discharge_mwh": top,
                "mean_over_p95": total.mean() / top,
                "typical_over_p95": total[states["typical"][inside]].mean() / top,
                "hot_over_p95": total[states["hot"][inside]].mean() / top,
                "typical_peak_over_p95_peak": peak[states["typical"][inside]].mean() / high_peak,
                "june_over_september": total[total.index.month == 6].mean() / total[total.index.month == 9].mean(),
            }
        )
    return pd.DataFrame(table), pd.DataFrame(ratios)


def long_frame(frame, late="O5"):
    days = main_results.season_days(config.S3A_LONG_YEARS)
    early = main_results.read_dated(config.OUTCOMES_EARLY_PATH, ("R_early",))["R_early"]
    if early.index.year.max() >= config.S3A_SOURCE_STEP_YEAR:
        raise ValueError("the early record reaches into the later one")
    controls, _ = simulate.load_controls(days)
    climate = main_results.load_climate(config.HOLDOUT_YEAR)
    return controls.join(climate).assign(O5=pd.concat([early, frame[late]]).reindex(days))


def long_second_stage(slopes, years, summers, era):
    table = summers.loc[years]
    labels = np.asarray(years)
    time = table["year"].to_numpy() if era == "linear" else (labels >= config.R1_STEP_YEAR).astype(float)
    source = (labels >= config.S3A_SOURCE_STEP_YEAR).astype(float)
    z = np.column_stack([np.ones(len(labels)), table["dryness"], time, source])
    inverse = main_results.coefficient_map(z)
    beta = inverse @ slopes
    df = len(labels) - z.shape[1]
    variance = ((slopes - z @ beta) ** 2).sum() / df
    return beta, np.sqrt(np.diag(inverse @ inverse.T) * variance), df


def long_row(result, summers, factor, era):
    beta, error, df = long_second_stage(result["slopes"], result["years"], summers, era)
    low, high = main_results.t_interval(beta[1], error[1], df)
    low, high = float(low * factor), float(high * factor)
    return {"x_obs_mw": float(beta[1] * factor), "low": low, "high": high, "t_df": int(df), "class": main_results.classify(low, high), "source_step_mw_per_c": float(beta[3])}


def long_record(frame, levels):
    rows, dropped, factors = [], [], {}
    for late in ("O5", "O5_supply"):
        data = long_frame(frame, late)
        factor = main_results.interaction_factor(data, levels)
        factors[late] = factor
        summers = main_results.summer_table(data)
        result = main_results.fit(data, "O5", levels, c2=True)
        for era in ("linear", "step"):
            rows.append({"outcome": f"R_early 2010-2017, {late} 2018-2026", "era": era, "days": len(result["rows"]), "summers": len(result["years"]), **long_row(result, summers, factor, era)})
        if late == "O5":
            for year in result["years"]:
                rest = main_results.fit(data[data.index.year != year], "O5", levels, c2=True)
                dropped.append({"outcome": rows[0]["outcome"], "left_out": int(year), **long_row(rest, summers, factor, "linear")})
    return pd.DataFrame(rows), pd.DataFrame(dropped), factors["O5"]


def threshold_numbers(frame, levels, climate):
    years = climate.index.year
    inside = (years >= config.BASELINE_START_YEAR) & (years <= config.BASELINE_END_YEAR) & config.season_mask(climate.index)
    heat = climate.loc[inside, "H1"].dropna()
    rows = []
    for label, share in config.P1_THRESHOLDS.items():
        hot = config.R1_HOT_C if label == "p95" else float(heat.quantile(share))
        for name in main_results.ROBUST_OUTCOMES:
            result = main_results.fit(frame, name, {**levels, "H1": (levels["H1"][0], hot)})
            spread = main_results.mean_interval(result["contrasts"])
            row = {"outcome": name, "hot_state": label, "hot_c": hot, "days_at_or_above": int((frame["H1"] >= hot).sum()), "mean_mw": spread["mean"], "low": spread["low"], "high": spread["high"], "per_c": spread["mean"] / (hot - levels["H1"][0])}
            rows.append({**row, **{str(y): c for y, c in zip(result["years"], result["contrasts"])}})
    return pd.DataFrame(rows)


def single_break(values, least=7):
    series = values.dropna()
    y = series.to_numpy(dtype=float)
    cuts = np.arange(least, len(y) - least + 1)
    loss = [((y[:c] - y[:c].mean()) ** 2).sum() + ((y[c:] - y[c:].mean()) ** 2).sum() for c in cuts]
    best = cuts[int(np.argmin(loss))]
    total = ((y - y.mean()) ** 2).sum()
    return {"first_day_after": series.index[best].date().isoformat(), "median_before": float(np.median(y[:best])), "median_after": float(np.median(y[best:])), "variance_explained": float(1 - min(loss) / total)}


def wind_gap(frame, hours):
    wind = main_results.hour_mean(hours, "wind", EVENING, frame.index)
    gap = frame["O5_windEIA"] - frame["O5"]
    table = pd.DataFrame({"gap": gap, "caiso": wind, "eia": wind - gap, "ratio": (wind - gap) / wind}).dropna()
    chosen = table[table.index.year.isin(config.P1_WIND_YEARS)]
    months = chosen.groupby([chosen.index.year, chosen.index.month]).agg(days=("gap", "size"), median_gap_mw=("gap", "median"), median_abs_gap_mw=("gap", lambda v: v.abs().median()), p10_gap_mw=("gap", lambda v: v.quantile(0.1)), p90_gap_mw=("gap", lambda v: v.quantile(0.9)), median_caiso_mw=("caiso", "median"), median_eia_mw=("eia", "median"), median_eia_over_caiso=("ratio", "median"))
    months = months.rename_axis(["year", "month"]).reset_index()
    weeks = chosen.assign(week=main_results.week_blocks(chosen.index), year=chosen.index.year).reset_index(names="date")
    weeks = weeks.groupby(["year", "week"]).agg(first_day=("date", "min"), days=("gap", "size"), median_gap_mw=("gap", "median"), median_eia_over_caiso=("ratio", "median")).reset_index()
    breaks = [{"year": year, "summer_median_gap_mw": table.loc[table.index.year == year, "gap"].median(), "summer_eia_over_caiso": table.loc[table.index.year == year, "ratio"].median(), **single_break(table.loc[table.index.year == year, "ratio"])} for year in config.V26_YEARS]
    return months, weeks, pd.DataFrame(breaks)


def coverage(frame, closure, clocks):
    rows = []
    for year in config.V26_YEARS:
        inside = frame.index.year == year
        part = closure[inside]
        clock = clocks[year]
        rows.append(
            {
                "year": year,
                "season_days": int(inside.sum()),
                "valid_evenings": int(frame.loc[inside, list(VALID_OUTCOMES)].notna().all(axis=1).sum()),
                "median_closure_mw": part.median(),
                "median_abs_closure_mw": part.abs().median(),
                "p95_abs_closure_mw": part.abs().quantile(0.95),
                "clock_shift": clock["best_shift"],
                "clock_r": clock["r"][str(clock["best_shift"])],
            }
        )
    return pd.DataFrame(rows)


def read_log(path, name):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return json.loads(config.REL_CHECKS_PATH.read_text(encoding="utf-8"))[name]


def load_clocks():
    first = read_log(config.OUTCOMES_LOG, "outcomes")["clock_hourly_changes"]
    last = read_log(config.V26_GATE_LOG, "gate")["numbers"]
    clocks = {int(year): {"best_shift": row["best_shift"], "r": {str(k): v for k, v in row["r"].items()}} for year, row in first.items()}
    clocks[config.HOLDOUT_YEAR] = {"best_shift": last["clock_shift"], "r": last["clock_correlations"]}
    return clocks


def load_closure(index):
    paths = (config.OUTCOMES_DAILY_PATH, config.V26_OUTCOMES_PATH)
    return pd.concat([main_results.read_dated(path, ("closure_evening",)) for path in paths])["closure_evening"].reindex(index)


def hourly_contrasts(frame, hours, levels, draws=config.R1_BOOTSTRAP_DRAWS):
    wide = wide_hours(hours)
    rows = frame.loc[frame.index.isin(wide.index)]
    wide = wide.loc[rows.index]
    stage = main_results.first_stage(rows, levels)
    y = wide.to_numpy(dtype=float)
    value = stage["contrast"] @ main_results.coefficient_map(stage["x"]) @ y
    low, high = interval_columns(main_results.bootstrap(stage["x"], stage["contrast"], y, rows.index, draws))
    names, clock = wide.columns.get_level_values(0), wide.columns.get_level_values(1)
    parts = [pd.DataFrame({"year": year, "source": names, "hour": clock, "contrast_mw": value[i], "low": low[i], "high": high[i]}) for i, year in enumerate(stage["years"])]
    return pd.concat(parts, ignore_index=True), rows


def hourly_sum_gap(table):
    cells = table.pivot(index=["year", "hour"], columns="source", values="contrast_mw")
    reported = cells[[*NON_GAS, *REPORTED_REST]].sum(axis=1) - (cells["demand"] - cells["closure"])
    defined = cells[["gas", "imports", "batteries", *NON_GAS]].sum(axis=1) - cells["demand"]
    return {"reported_sources_mw": float(reported.abs().max()), "defined_gas_mw": float(defined.abs().max())}


def evening_check(table, rows, frame, levels):
    evening = table[table["hour"].isin(EVENING)].groupby(["source", "year"])["contrast_mw"].mean()
    out = []
    for source, name in main_results.SOURCES.items():
        full = main_results.fit(frame, name, levels)
        same = main_results.fit(rows, name, levels)
        for i, year in enumerate(full["years"]):
            value = evening[(source, year)]
            sizes = [int((part["rows"].index.year == year).sum()) for part in (full, same)]
            out.append({"source": source, "year": int(year), "hourly_mean_mw": value, "t1_mw": full["contrasts"][i], "t1_same_days_mw": same["contrasts"][i], "gap_t1_mw": value - full["contrasts"][i], "gap_same_days_mw": value - same["contrasts"][i], "days_t1": sizes[0], "days_hourly": sizes[1]})
    result = pd.DataFrame(out)
    if result["gap_same_days_mw"].abs().max() > LIMIT_MW:
        raise ValueError("the hourly contrasts do not average to T1 on the same days")
    return result


def day_means(frame, hours):
    wide = wide_hours(hours)
    rows = frame.loc[frame.index.isin(wide.index)]
    out = []
    for state, chosen in day_states(rows).items():
        for year in config.V26_YEARS:
            days = rows.index[chosen & (rows.index.year == year)]
            mean = wide.loc[days].mean()
            out.append(pd.DataFrame({"state": state, "year": year, "days": len(days), "source": mean.index.get_level_values(0), "hour": mean.index.get_level_values(1), "mean_mw": mean.to_numpy()}))
    return pd.concat(out, ignore_index=True)


def fitted_lines(frame, levels, points=60):
    out = []
    for name in ("O5", "O2", "O6"):
        rows = frame[frame[name].notna()]
        stage = main_results.first_stage(rows, levels)
        beta = main_results.coefficient_map(stage["x"]) @ rows[name].to_numpy(dtype=float)
        typical, _ = level_targets(stage, rows, levels)
        count = len(stage["years"])
        for i, year in enumerate(stage["years"]):
            heat = rows.loc[rows.index.year == year, "H1"]
            grid = np.linspace(heat.min(), heat.max(), points)
            target = np.repeat(typical[[i]], points, axis=0)
            target[:, count + i] = grid - levels["H1"][0]
            curve = natural_part(rows["H1"], grid)
            target[:, 2 * count : 2 * count + curve.shape[1]] = curve
            out.append(pd.DataFrame({"outcome": name, "year": int(year), "h1_c": grid, "fitted_mw": target @ beta}))
    return pd.concat(out, ignore_index=True)


def need_surface(frame, heat_points=81, dry_points=41):
    rows = frame[frame["O5"].notna()]
    x, _ = main_results.pooled_design(rows, False, False)
    beta = main_results.coefficient_map(x) @ rows["O5"].to_numpy(dtype=float)
    heat = np.linspace(rows["H1"].min(), rows["H1"].max(), heat_points)
    dry = np.linspace(rows["D1"].min(), rows["D1"].max(), dry_points)
    grid_heat, grid_dry = (part.ravel() for part in np.meshgrid(heat, dry))
    basis = main_results.natural_spline(grid_heat, main_results.quantile_knots(rows["H1"], config.R1_SPLINE_DF))
    target = np.repeat(x.mean(axis=0)[None, :], len(grid_heat), axis=0)
    width = basis.shape[1]
    target[:, 1] = grid_dry
    target[:, 2 : 2 + width] = basis
    target[:, 2 + width] = (grid_heat - config.R1_CENTRE_C) * rows["year_centred"].mean()
    return pd.DataFrame({"h1_c": grid_heat, "d1": grid_dry, "need_mw": target @ beta})


def hottest_day(frame):
    return frame["H1"].idxmax()


def driest_summer(frame):
    return int(frame.groupby(frame.index.year)["D1"].mean().idxmax())


def grid_day(year, month, day, name):
    return climate_source.open_month(year, month, name).sel(time=pd.Timestamp(year, month, day)).values


def grid_info(frame):
    day, year = hottest_day(frame), driest_summer(frame)
    end = pd.Timestamp(year, config.SEASON_MONTHS[0], 1) - pd.Timedelta(days=1)
    window = pd.date_range(end=end, periods=365, freq="D")
    return {"hottest_day": day.date().isoformat(), "hottest_day_h1_c": float(frame.loc[day, "H1"]), "driest_summer": year, "window": [window[0].date().isoformat(), window[-1].date().isoformat()]}


def original_grids(info):
    day = pd.Timestamp(info["hottest_day"])
    normal = np.mean([grid_day(year, day.month, day.day, "tmax") for year in range(config.BASELINE_START_YEAR, config.BASELINE_END_YEAR + 1)], axis=0)
    hot = grid_day(day.year, day.month, day.day, "tmax")
    window = pd.date_range(*info["window"], freq="D")
    months = [climate_source.open_month(m.year, m.month, "prcp").sel(time=slice(window[0], window[-1])) for m in window.to_period("M").unique()]
    if sum(part.sizes["time"] for part in months) != len(window):
        raise ValueError("the dry window is not complete")
    total = sum(part.values.sum(axis=0) for part in months)
    clim, land = load_rain_normal()
    lat, lon = climate_source.grid_axes()
    grid_lon, grid_lat = np.meshgrid(lon, lat)
    keep = land & np.isfinite(hot)
    return pd.DataFrame({"lat": grid_lat[keep], "lon": grid_lon[keep], "tmax_c": hot[keep], "tmax_normal_c": normal[keep], "tmax_anomaly_c": (hot - normal)[keep], "prcp_mm": total[keep], "prcp_normal_mm": clim[keep] * len(window), "prcp_percent": 100 * total[keep] / (clim[keep] * len(window))})


def climate_grids(frame):
    info = grid_info(frame)
    if not config.REL_GRIDS_PATH.exists():
        return original_grids(info), info
    kept = json.loads(config.REL_CHECKS_PATH.read_text(encoding="utf-8"))["grids"]
    if any(kept[name] != info[name] for name in ("hottest_day", "driest_summer", "window")):
        raise ValueError("the stored grids belong to other days")
    return pd.read_csv(config.REL_GRIDS_PATH, float_precision="round_trip"), info


def load_rain_normal():
    with xr.open_dataset(climate_source.CLIMATOLOGY_PATH) as stored:
        return stored["prcp_clim"].values.copy(), stored["land_mask"].values.astype(bool)


def month_number(year, month):
    return pd.to_numeric(year, errors="coerce") * 12 + pd.to_numeric(month, errors="coerce") - 1


def read_fleet():
    book = eia860.EXTRACT_DIR / eia860.GENERATOR_WORKBOOK
    plants, _ = eia860.read_sheet(eia860.EXTRACT_DIR / PLANT_WORKBOOK, "Plant")
    plants = plants[["Plant Code", "Latitude", "Longitude", "Balancing Authority Code"]]
    columns = ["Plant Code", "Plant Name", "State", "Generator ID", "Technology", "Prime Mover", "Energy Source 1", "Nameplate Capacity (MW)", "Status", "Operating Month", "Operating Year"]
    running, _ = eia860.read_sheet(book, "Operable")
    retired, _ = eia860.read_sheet(book, "Retired and Canceled")
    retired = retired[retired["Status"].astype(str).str.strip() == "RE"]
    units = pd.concat([running[columns], retired[[*columns, "Retirement Month", "Retirement Year"]]], ignore_index=True)
    return units.merge(plants, on="Plant Code", how="left", validate="many_to_one")


def classify_fleet(units):
    out = pd.DataFrame(
        {
            "plant_code": pd.to_numeric(units["Plant Code"], errors="coerce"),
            "plant_name": units["Plant Name"],
            "state": units["State"].astype("string").str.strip(),
            "generator_id": units["Generator ID"].astype(str),
            "area": units["Balancing Authority Code"].astype("string").str.strip().replace("", pd.NA),
            "lat": pd.to_numeric(units["Latitude"], errors="coerce"),
            "lon": pd.to_numeric(units["Longitude"], errors="coerce"),
            "mw": pd.to_numeric(units["Nameplate Capacity (MW)"], errors="coerce"),
            "start": month_number(units["Operating Year"], units["Operating Month"]),
            "end": month_number(units["Retirement Year"], units["Retirement Month"]),
            "status": units["Status"].astype("string").str.strip(),
        }
    )
    gas = units["Energy Source 1"].astype(str).str.strip() == "NG"
    battery = units["Prime Mover"].astype(str).str.strip() == "BA"
    out["kind"] = np.select([gas, battery], ["gas", "batteries"], default="")
    return out[out["kind"] != ""]


def installed(units, year):
    last = year * 12 + 11
    return units[(units["start"] <= last) & (units["end"].isna() | (units["end"] > last))]


def in_operating_area(units):
    return units["area"].eq(OPERATING_AREA).fillna(False).astype(bool)


def without_area(units):
    return (units["area"].isna() & (units["state"] == "CA")).fillna(False).astype(bool)


def original_fleet():
    units = classify_fleet(read_fleet())
    return units[in_operating_area(units) | without_area(units)]


def load_fleet():
    if not config.REL_FLEET_PATH.exists():
        return original_fleet()
    return pd.read_csv(config.REL_FLEET_PATH, dtype={"generator_id": str}, float_precision="round_trip")


def fleet_numbers(units):
    area = units[in_operating_area(units)]
    orphan = units[without_area(units)]
    plants, totals = [], []
    for year in config.P1_FLEET_YEARS:
        now, lost = installed(area, year), installed(orphan, year)
        table = now.groupby(["kind", "plant_code"], as_index=False).agg(plant_name=("plant_name", "first"), state=("state", "first"), lat=("lat", "first"), lon=("lon", "first"), mw=("mw", "sum"), units=("mw", "size"))
        plants.append(table.assign(year=year))
        for kind in ("gas", "batteries"):
            part = now[now["kind"] == kind]
            missing = lost[lost["kind"] == kind]
            totals.append({"year": year, "kind": kind, "mw": part["mw"].sum(), "plants": part["plant_code"].nunique(), "units": len(part), "in_california_mw": part.loc[part["state"] == "CA", "mw"].sum(), "out_of_state_mw": part.loc[part["state"] != "CA", "mw"].sum(), "not_operating_status_mw": part.loc[part["status"].isin(["OA", "OS"]), "mw"].sum(), "no_coordinates_mw": part.loc[part["lat"].isna() | part["lon"].isna(), "mw"].sum(), "no_area_mw": missing["mw"].sum(), "mw_with_no_area": part["mw"].sum() + missing["mw"].sum()})
    listed = orphan.sort_values(["kind", "plant_code", "generator_id"]).copy()
    for name in ("start", "end"):
        listed[name] = [f"{int(v) // 12}-{int(v) % 12 + 1:02d}" if pd.notna(v) else "" for v in listed[name]]
    return pd.concat(plants, ignore_index=True), pd.DataFrame(totals), listed.drop(columns=["area", "lat", "lon"])


def run(frame, levels, draws=config.R1_BOOTSTRAP_DRAWS, progress=lambda message: None):
    hours = load_hours()
    climate = main_results.load_climate(config.HOLDOUT_YEAR)
    tables, info = {}, {"levels": levels, "days": len(frame)}
    tables["n1_levels"] = level_numbers(frame, levels, draws)
    tables["n1_plain_means"] = plain_means(frame)
    tables["n2_need_split"] = need_split(frame, hours, levels)
    progress("N1 and N2 done")
    tables["n3_batteries"], tables["n3_use_ratio"] = battery_numbers(frame, hours, levels, draws)
    tables["n4_long_record"], tables["n4_leave_one_out"], info["long_factor"] = long_record(frame, levels)
    tables["n5_threshold"] = threshold_numbers(frame, levels, climate)
    progress("N3 to N5 done")
    tables["n6_wind_gap"], tables["n6_wind_gap_weeks"], tables["n6_wind_break"] = wind_gap(frame, hours)
    tables["n7_coverage"] = coverage(frame, load_closure(frame.index), load_clocks())
    tables["n8_hours"], rows = hourly_contrasts(frame, hours, levels, draws)
    info["hourly_sum_gap"] = hourly_sum_gap(tables["n8_hours"])
    info["days_without_24_hours"] = [d.date().isoformat() for d in frame.index.difference(rows.index)]
    tables["n8_evening_check"] = evening_check(tables["n8_hours"], rows, frame, levels)
    progress("N6 to N8 done")
    tables["n9_fleet"], tables["n9_fleet_totals"], tables["n9_no_area"] = fleet_numbers(load_fleet())
    progress("N9 done")
    tables["f1_day_means"] = day_means(frame, hours)
    tables["f2_lines"] = fitted_lines(frame, levels)
    tables["f4_need_surface"] = need_surface(frame)
    tables["f4_grids"], info["grids"] = climate_grids(frame)
    progress("figure data done")
    return tables, info
