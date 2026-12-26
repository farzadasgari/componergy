import numpy as np
import pandas as pd

from componergy.daily import config
from componergy.daily.models import main_results, paper_numbers
from componergy.daily.plotting import STACK

MEMBERS = {"steady": paper_numbers.STEADY, "hydro": ("large_hydro", "small_hydro")}
SOURCE_OUTCOME = {"gas": "O2", "imports": "O4", "batteries": "O6"}
STATES = ("typical", "hot", "added")
EARLY, LATE = (1951, 1980), (1997, 2026)


def read(name):
    return pd.read_csv(config.P1_TABLE_PATHS[name])


def read_v26(name):
    return pd.read_csv(config.OUT_TABLES / f"v26_{name}.csv")


def group_sources(part, column):
    wide = part.pivot(index="hour", columns="source", values=column)
    out = pd.DataFrame({name: wide[list(MEMBERS.get(name, (name,)))].sum(axis=1, skipna=False) for name in STACK})
    return out.assign(demand=wide["demand"])


def stack_bands(values):
    bands = []
    for sign in (1, -1):
        edge = np.zeros(len(values))
        for name in STACK:
            part = np.clip(sign * values[name].to_numpy(), 0, None)
            if part.max() <= 0:
                continue
            outer = edge + part
            low, high = (edge, outer) if sign > 0 else (-outer, -edge)
            bands.append({"source": name, "low": low, "high": high})
            edge = outer
    return bands


def trend_grid(name, sign):
    table = pd.read_csv(config.P1_TREND_CSV)
    land = table[f"{name}_q_value"].notna()
    table["value"] = (sign * table[f"{name}_slope_per_decade"]).where(land)
    value = table.pivot(index="lat", columns="lon", values="value")
    q = table.pivot(index="lat", columns="lon", values=f"{name}_q_value")
    return {"value": value.to_numpy(), "q": q.to_numpy(), "lat": value.index.to_numpy(), "lon": value.columns.to_numpy()}


def trend_table(name, sign, label):
    grid = trend_grid(name, sign)
    lon, lat = np.meshgrid(grid["lon"], grid["lat"])
    table = pd.DataFrame({"latitude": lat.ravel(), "longitude": lon.ravel(), label: grid["value"].ravel(), "q_value": grid["q"].ravel()})
    return table.dropna(subset=[label]).reset_index(drop=True)


def day_of_summer(index):
    return (index - pd.to_datetime(index.year.astype(str) + "-06-01")).days


def summer_heat():
    climate = main_results.load_climate(config.HOLDOUT_YEAR)
    rows = climate[config.season_mask(climate.index)]
    day = day_of_summer(rows.index)
    base = rows["H1"][rows.index.year <= config.BASELINE_END_YEAR]
    normal = base.groupby(day_of_summer(base.index)).mean().rolling(config.CLIM_WINDOW_DAYS, center=True, min_periods=1).mean()
    dry = rows.groupby(rows.index.year)["D1"].mean()
    table = pd.DataFrame({"date": rows.index, "summer": rows.index.year, "day_of_summer": day, "daily_maximum_c": rows["H1"].to_numpy()})
    table["normal_c"] = table["day_of_summer"].map(normal)
    table["difference_from_normal_c"] = table["daily_maximum_c"] - table["normal_c"]
    table["dryness_mean_of_summer"] = table["summer"].map(dry)
    return table


def plants(year):
    fleet = read("n9_fleet")
    part = fleet[(fleet["year"] == year) & (fleet["state"] == "CA")]
    table = part[["kind", "plant_name", "lat", "lon", "mw"]].rename(columns={"kind": "source", "lat": "latitude", "lon": "longitude", "mw": "capacity_mw"})
    return table.sort_values(["source", "capacity_mw"], ascending=[False, False]).reset_index(drop=True)


def fig1(frame):
    heat = summer_heat()
    hot = heat.assign(hot=heat["daily_maximum_c"] >= config.R1_HOT_C).groupby("summer")["hot"].sum().rename("hot_days").reset_index()
    return {
        "a": trend_table("STI", 1, "warming_per_decade_standardized"),
        "b": trend_table("SAPEI", -1, "drying_per_decade_standardized"),
        "c": plants(config.P1_FLEET_YEARS[0]),
        "d": plants(config.P1_FLEET_YEARS[-1]),
        "e": heat,
        "f": hot,
    }


def fig2(frame):
    hours = paper_numbers.load_hours()
    table = hours[["date", "hour", "gas", "imports", "batteries"]].sort_values(["date", "hour"])
    table = table.rename(columns={name: f"{name}_mw" for name in SOURCE_OUTCOME})
    table.insert(2, "daily_maximum_c", table["date"].map(frame["H1"]))
    full = pd.MultiIndex.from_product([frame.index, range(24)], names=["date", "hour"])
    if table.duplicated(["date", "hour"]).any() or not table["date"].isin(frame.index).all():
        raise ValueError("an hour is repeated or outside the summers")
    table = table.set_index(["date", "hour"]).reindex(full).reset_index()
    return {"": table.assign(daily_maximum_c=table["date"].map(frame["H1"]))}


def supply(years):
    means, hours = read("f1_day_means"), read("n8_hours")
    tables = []
    for year in years:
        for state in STATES:
            if state == "added":
                part, column = hours[hours["year"] == year], "contrast_mw"
            else:
                part, column = means[(means["year"] == year) & (means["state"] == state)], "mean_mw"
            table = group_sources(part, column).add_suffix("_mw").reset_index()
            table.insert(0, "days", int(part["days"].iloc[0]) if state != "added" else pd.NA)
            table.insert(0, "state", state)
            table.insert(0, "summer", year)
            tables.append(table)
    return tables


def fig3(frame):
    return dict(zip("abcdefghi", supply(config.P1_DAY_YEARS)))


def fig4(frame):
    lines, out = read("f2_lines"), {}
    for letter, (outcome, label) in zip("abc", (("O5", "need_mw"), ("O2", "gas_mw"), ("O6", "batteries_mw"))):
        rows = frame[frame[outcome].notna()]
        points = pd.DataFrame({"kind": "evening", "summer": rows.index.year, "date": rows.index.strftime("%Y-%m-%d"), "daily_maximum_c": rows["H1"].to_numpy(), label: rows[outcome].to_numpy()})
        part = lines[lines["outcome"] == outcome]
        fitted = pd.DataFrame({"kind": "fitted line", "summer": part["year"], "date": "", "daily_maximum_c": part["h1_c"], label: part["fitted_mw"]})
        out[letter] = pd.concat([points, fitted], ignore_index=True)
    return out


def fig5(frame):
    hours, levels, out = read("n8_hours"), read("n1_levels"), {}
    means = read_v26("w1_t1_mean").set_index("outcome")
    for letter, source in zip("abc", SOURCE_OUTCOME):
        part = hours[hours["source"] == source]
        out[letter] = part[["year", "hour", "contrast_mw"]].rename(columns={"year": "summer", "contrast_mw": f"{source}_change_mw"}).reset_index(drop=True)
    for letter, (source, outcome) in zip("def", SOURCE_OUTCOME.items()):
        part = levels[levels["outcome"] == outcome]
        rows = pd.DataFrame({"summer": part["year"].astype(str), "change_mw": part["contrast_mw"], "low_mw": part["contrast_mw_low"], "high_mw": part["contrast_mw_high"]})
        mean = means.loc[outcome]
        last = pd.DataFrame({"summer": ["mean of nine summers"], "change_mw": [mean["mean"]], "low_mw": [mean["low"]], "high_mw": [mean["high"]]})
        out[letter] = pd.concat([rows, last], ignore_index=True)
    return out


def interaction_rows():
    main = read_v26("w1_t4_interaction").set_index(["outcome", "era"])
    long = read("n4_long_record").set_index(["outcome", "era"])
    first = next(name for name in long.index.get_level_values(0) if name.endswith("O5 2018-2026"))
    found = (
        ("Main model", main.loc[("O5", "linear")]),
        ("EIA wind", main.loc[("O5_windEIA", "linear")]),
        ("Sum of supply", main.loc[("O5_supply", "linear")]),
        ("Step in 2021", main.loc[("O5", "step")]),
        ("2010–2026", long.loc[(first, "linear")]),
        ("2010–2026, step", long.loc[(first, "step")]),
    )
    return pd.DataFrame([{"model": label, "extra_need_mw": row["x_obs_mw"], "low_mw": row["low"], "high_mw": row["high"]} for label, row in found])


def fig6(frame):
    grids = read("f4_grids").rename(columns={"lat": "latitude", "lon": "longitude", "tmax_c": "daily_maximum_c", "tmax_normal_c": "normal_c", "tmax_anomaly_c": "difference_from_normal_c", "prcp_mm": "precipitation_mm", "prcp_normal_mm": "normal_mm", "prcp_percent": "percent_of_normal"})
    rows = frame[frame["O5"].notna()]
    points = pd.DataFrame({"kind": "evening", "date": rows.index.strftime("%Y-%m-%d"), "daily_maximum_c": rows["H1"].to_numpy(), "dryness_standardized": rows["D1"].to_numpy(), "need_mw": rows["O5"].to_numpy()})
    surface = read("f4_need_surface").rename(columns={"h1_c": "daily_maximum_c", "d1": "dryness_standardized"})
    return {
        "a": grids[["latitude", "longitude", "daily_maximum_c", "normal_c", "difference_from_normal_c"]],
        "b": grids[["latitude", "longitude", "precipitation_mm", "normal_mm", "percent_of_normal"]],
        "c": pd.concat([points, surface.assign(kind="fitted surface", date="")[points.columns]], ignore_index=True),
        "d": interaction_rows(),
    }


def coverage(frame):
    closure = paper_numbers.load_closure(frame.index)
    days = pd.DataFrame({"summer": frame.index.year, "day_of_summer": day_of_summer(frame.index), "closure_mw": closure.to_numpy()}, index=frame.index)
    return days, read("n7_coverage")


MAIN = {"fig1": fig1, "fig2": fig2, "fig3": fig3, "fig4": fig4, "fig5": fig5, "fig6": fig6}

NOTES = {
    "fig1_a": "trend of the monthly standardized temperature index by grid cell, per decade, with q values",
    "fig1_b": "trend of the three-month standardized antecedent precipitation evapotranspiration index by grid cell, per decade, sign reversed, with q values",
    "fig1_c": "gas and battery plants in California at the end of 2018, nameplate capacity",
    "fig1_d": "gas and battery plants in California at the end of 2025, nameplate capacity",
    "fig1_e": "daily maximum temperature on every summer day since 1951, its normal, the difference, and the mean dryness of the summer",
    "fig1_f": "number of hot days (33.86 °C or more) in each summer",
    "fig2": "all four panels: daily maximum temperature and hourly gas, imports and batteries, local hour of the start; empty cells are hours without a complete record",
    **{f"fig3_{letter}": f"supply by hour, summer {year}, {text}" for letter, (year, text) in zip("abcdefghi", [(y, t) for y in config.P1_DAY_YEARS for t in ("mean of typical days", "mean of hot days", "modelled change between 29.15 and 33.86 °C")])},
    "fig4_a": "evening need against the daily maximum temperature, every evening and the fitted line of each summer",
    "fig4_b": "evening gas against the daily maximum temperature, every evening and the fitted line of each summer",
    "fig4_c": "evening battery supply against the daily maximum temperature, every evening and the fitted line of each summer",
    "fig5_a": "modelled change in gas on a hot day by summer and hour",
    "fig5_b": "modelled change in imports on a hot day by summer and hour",
    "fig5_c": "modelled change in batteries on a hot day by summer and hour",
    "fig5_d": "evening change in gas by summer with 95% bootstrap intervals, and the mean with its 95% t interval",
    "fig5_e": "evening change in imports by summer with 95% bootstrap intervals, and the mean with its 95% t interval",
    "fig5_f": "evening change in batteries by summer with 95% bootstrap intervals, and the mean with its 95% t interval",
    "fig6_a": "daily maximum temperature on 7 September 2020 by grid cell, its normal and the difference",
    "fig6_b": "precipitation from June 2020 to May 2021 by grid cell, its normal and the percentage of normal",
    "fig6_c": "evening need by temperature and dryness, every evening and the fitted additive surface",
    "fig6_d": "need beyond the sum of the heat and dryness effects in six models, with 95% intervals",
}
