import numpy as np
import pandas as pd

from componergy.daily import config, figure_data
from componergy.daily import supplement_data as data
from componergy.figures.trend_stats import compute_linear_trend_with_ci

INDICES = ("STI", "SAPEI", "SCDHI")
SIGN = {"STI": 1, "SAPEI": -1, "SCDHI": -1, "Demand": 1}
DRAWN = {"STI": "sti", "SAPEI": "minus_sapei", "SCDHI": "minus_scdhi", "Demand": "demand"}
KINDS = {"Heatwave": "hot", "Drought": "dry", "Compound": "hot and dry"}
SOURCES = {"Fossil": "fossil", "Hydro": "hydro", "Solar": "solar", "Wind": "wind", "Nuclear": "nuclear", "Other Renewable": "other_renewable"}
STATE_TEXT = {"typical": "mean of typical days", "hot": "mean of hot days", "added": "modelled change between 29.15 and 33.86 °C"}


def si1(frame):
    tables = figure_data.supply(config.V26_YEARS)
    return {f"{table['summer'].iloc[0]}_{table['state'].iloc[0]}": table for table in tables}


def si2(frame):
    days, table = figure_data.coverage(frame)
    days = days.rename_axis("date").reset_index()
    days["date"] = days["date"].dt.strftime("%Y-%m-%d")
    return {"a": days, "b": table[["year", "median_abs_closure_mw", "valid_evenings"]].rename(columns={"year": "summer"})}


def month_text(values):
    return pd.DatetimeIndex(values).strftime("%Y-%m")


def si3(frame):
    signals, cells = data.old("signals", parse_dates=["time"]).set_index("time"), data.monthly("cells").set_index("month")
    trends, out = data.old("trends"), {}
    for letter, name in zip("abc", INDICES):
        series = signals[f"{name}_z"].dropna()
        fitted, _ = compute_linear_trend_with_ci(series)
        lines = pd.DataFrame({name.lower(): series, "mean_12_months": series.rolling(12, center=True, min_periods=12).mean(), "linear_trend": np.asarray(fitted)}, index=series.index)
        table = lines.join((cells[name] * 100).rename("share_of_cells_percent"), how="outer")
        table.insert(0, "month", month_text(table.index))
        out[letter] = table.reset_index(drop=True)
    for letter, name in zip("def", INDICES):
        inside = trends[trends[f"{name}_q_value"].notna()]
        out[letter] = pd.DataFrame({"latitude": inside["lat"], "longitude": inside["lon"], f"{DRAWN[name]}_per_decade": SIGN[name] * inside[f"{name}_slope_per_decade"]}).reset_index(drop=True)
    return out


def by_place(stored, column, label):
    table, out = data.old(stored), {}
    for letter, name in zip("abc", INDICES):
        part = table[table["Index"] == name]
        out[letter] = pd.DataFrame({"year": part["year"], label: part[column], DRAWN[name]: SIGN[name] * part["value"]}).reset_index(drop=True)
    return out


def si4(frame):
    return by_place("lat", "lat", "latitude")


def si5(frame):
    return by_place("lon", "lon", "longitude")


def si6(frame):
    table = data.old("sites").dropna(subset=list(INDICES))
    out = {}
    for letter, name in zip("abcdef", table["Site"].unique()):
        part = table[table["Site"] == name]
        out[letter] = pd.DataFrame({"site": name, "month": month_text(part["Date"]), "sti": part["STI"].to_numpy(), "sapei": part["SAPEI"].to_numpy(), "scdhi": part["SCDHI"].to_numpy()})
    return out


def mix_months(names):
    table = data.monthly("mix")
    shares = table[list(names)].rename(columns=lambda name: f"{SOURCES[name]}_percent")
    shares.insert(0, "month", month_text(table["month"]))
    return shares, table


def mix_changes(names):
    stored = data.old("generation").query("Mode == 'adjusted_share'").set_index(["Source", "Event"])
    rows = [{"source": SOURCES[name], "months": label, "number_of_months": int(stored.loc[(name, event), "N_event"]), "change_sd": stored.loc[(name, event), "Delta_z"]} for name in names for event, label in KINDS.items()]
    return pd.DataFrame(rows)


def si7(frame):
    shares, table = mix_months(SOURCES)
    return {"a": shares.assign(hot_and_dry_month=table["Compound"].to_numpy()), "b": mix_changes(SOURCES)}


def si8(frame):
    out = {}
    for first, second, name in (("a", "b", "Fossil"), ("c", "d", "Hydro")):
        shares, table = mix_months((name,))
        fitted, _ = compute_linear_trend_with_ci(table.set_index("month")[name])
        out[first] = shares.assign(linear_trend_percent=np.asarray(fitted), hot_and_dry_month=table["Compound"].to_numpy())
        out[second] = mix_changes((name,))
    return out


def si9(frame):
    table = data.old("regions").merge(data.old("codes")[["Region", "Abbreviation"]], on="Region", validate="many_to_one")
    table = table.rename(columns={"Region": "region", "Abbreviation": "region_code", "Delta_pct": "change_percent", "Delta_z": "change_sd"})
    out = {}
    for letter, (event, label) in zip("abc", KINDS.items()):
        out[letter] = table[table["Event"] == event].assign(months=label)[["region", "region_code", "months", "change_percent", "q_value"]].reset_index(drop=True)
    out["d"] = table.assign(months=table["Event"].map(KINDS))[["region", "region_code", "months", "change_sd", "q_value"]]
    return out


def si10(frame):
    table, out = data.monthly("regions"), {}
    for letter, name in zip("abcd", SIGN):
        part = table[table["series"] == name]
        out[letter] = pd.DataFrame({"region": part["region"].to_numpy(), "month": month_text(part["month"]), f"{DRAWN[name]}_standardized": SIGN[name] * part["value"].to_numpy()})
    return out


def si11(frame):
    table = data.old("sectors").rename(columns={"Sector": "sector", "Delta_z": "change_sd", "Delta_GWh": "change_gwh", "p_exact": "p_value_not_corrected", "Delta_pct": "change_percent"})
    table["months"] = table["Event"].map(KINDS)
    for side, label in (("lo", "low_percent"), ("hi", "high_percent")):
        table[label] = 100 * table[f"CI_{side}_native"] / table["Baseline_mean"]
    return {
        "a": table[["sector", "months", "change_sd", "change_gwh", "p_value_not_corrected", "q_value"]],
        "b": table[["sector", "months", "change_percent", "low_percent", "high_percent"]],
    }


def si12(frame):
    table = data.old("overlap").rename(columns={"Region": "region", "Sector": "sector", "Cooccurrence_Frequency": "share_of_hot_and_dry_months", "N_CDHE_months": "hot_and_dry_months", "N_concurrent": "of_these_with_high_demand"})
    return {"": table[["region", "sector", "share_of_hot_and_dry_months", "hot_and_dry_months", "of_these_with_high_demand"]]}


SUPPLEMENT = {"si1": si1, "si2": si2, "si3": si3, "si4": si4, "si5": si5, "si6": si6, "si7": si7, "si8": si8, "si9": si9, "si10": si10, "si11": si11, "si12": si12}

SITES = ("Eureka", "Sacramento", "Fresno", "San Luis Obispo", "Los Angeles", "Barstow")
LONG = {"STI": "standardized temperature index", "SAPEI": "three-month standardized antecedent precipitation evapotranspiration index", "SCDHI": "standardized compound drought and heat index"}
REVERSED = {"STI": "", "SAPEI": ", sign reversed", "SCDHI": ", sign reversed"}

NOTES = {
    **{f"si1_{year}_{state}": f"supply by hour, summer {year}, {text}" for year in config.V26_YEARS for state, text in STATE_TEXT.items()},
    "si2_a": "demand minus all reported supply, mean from 17:00 to 22:00 on each day; empty cells are evenings without a complete record",
    "si2_b": "median absolute closure and number of evenings with a complete record in each summer",
    **{f"si3_{letter}": f"statewide monthly {LONG[name]} (three-month mean), its 12-month mean and linear trend, and the share of grid cells beyond their threshold (three-month mean)" for letter, name in zip("abc", INDICES)},
    **{f"si3_{letter}": f"trend of the {LONG[name]} per decade by grid cell{REVERSED[name]}" for letter, name in zip("def", INDICES)},
    **{f"si4_{letter}": f"annual mean {LONG[name]} by latitude and year{REVERSED[name]}" for letter, name in zip("abc", INDICES)},
    **{f"si5_{letter}": f"annual mean {LONG[name]} by longitude and year{REVERSED[name]}" for letter, name in zip("abc", INDICES)},
    **{f"si6_{letter}": f"monthly temperature, drought and compound index at the grid cell nearest to {site}" for letter, site in zip("abcdef", SITES)},
    "si7_a": "monthly share of each source in generation inside California (three-month mean); hot and dry months are marked with 1",
    "si7_b": "difference of the share of each source from normal months in hot, dry, and hot and dry months, in standard deviations",
    "si8_a": "monthly fossil share of generation inside California (three-month mean) and its linear trend; hot and dry months are marked with 1",
    "si8_b": "difference of the fossil share from normal months, in standard deviations",
    "si8_c": "monthly hydropower share of generation inside California (three-month mean) and its linear trend; hot and dry months are marked with 1",
    "si8_d": "difference of the hydropower share from normal months, in standard deviations",
    **{f"si9_{letter}": f"change in electricity demand by climate region in {label} months, relative to normal months" for letter, label in zip("abc", KINDS.values())},
    "si9_d": "change in electricity demand by climate region in hot, dry, and hot and dry months, in standard deviations",
    **{f"si10_{letter}": f"standardized monthly anomaly (three-month mean) of {text} by climate region" for letter, text in zip("abcd", ("the temperature index", "the drought index, sign reversed", "the compound index, sign reversed", "electricity demand"))},
    "si11_a": "change in electricity demand by sector in standard deviations and GWh, with p values before and q values after correction",
    "si11_b": "change in electricity demand by sector in per cent, with 95% intervals",
    "si12": "share of the hot and dry months of each climate region in which demand of the sector is above its 90th percentile",
}
