import json

import numpy as np
import pandas as pd
import xarray as xr

from componergy.analysis.events import classify_compound, classify_drought, classify_heatwave
from componergy.analysis.regions import build_county_to_region_map
from componergy.daily import config
from componergy.daily.data import atomic
from componergy.figures import generation, regional, trend_stats
from componergy.figures.composite_stats import compute_composite_table
from componergy.paths import COUNTY_CONSUMPTION_XLSX, GENERATION_MONTHLY_FILE

INDICES = {"STI": "sti", "SAPEI": "sapei_3m", "SCDHI": "scdhi_3m"}
CLASSIFY = {"STI": classify_heatwave, "SAPEI": classify_drought, "SCDHI": classify_compound}
FOOTPRINT_KEYS = {"STI": "Heatwave footprint (STI > 90th pct)", "SAPEI": "Drought footprint (SAPEI < 10th pct)", "SCDHI": "Compound footprint (SCDHI < 10th pct)"}
REGION_SERIES = {"STI": "sti_z", "SAPEI": "sapei_z", "SCDHI": "scdhi_z", "Demand": "electricity_z"}
EVENTS = ("Heatwave", "Drought", "Compound")
SOURCES = ("Fossil", "Hydro", "Solar", "Wind", "Nuclear", "Other Renewable")
SMOOTH_MONTHS = 3
FOLDERS = {
    "signals": "figure_01/figure_01_statewide_signals.csv",
    "trends": "figure_01/figure_01_gridded_trends.csv",
    "generation": "figure_02/figure_02_composite.csv",
    "regions": "figure_04/figure_04_event_composites.csv",
    "codes": "figure_04/figure_04_region_abbreviations.csv",
    "sectors": "figure_05/figure_05_sector_composites.csv",
    "lags": "figure_03/figure_03_lag_scan_legacy_method.csv",
    "overlap": "supplementary/figure_S1_cooccurrence_frequency.csv",
    "lat": "supplementary/figure_S2_hovmoller_annual_lat.csv",
    "lon": "supplementary/figure_S3_hovmoller_annual_lon.csv",
    "sites": "supplementary/figure_S6_S7_site_series.csv",
}


def old(name, **options):
    return pd.read_csv(config.MONTHLY_FIGURES_DIR / FOLDERS[name], **options)


def old_log(path):
    return json.loads((config.MONTHLY_FIGURES_DIR / path).read_text(encoding="utf-8"))


def cell_shares():
    out = {}
    for name, variable in INDICES.items():
        with xr.open_dataset(config.MONTHLY_INDICES_PATH) as stored:
            field = stored[variable].load()
        share = trend_stats.compute_footprint_fraction(CLASSIFY[name](field), field).to_series()
        out[name] = share.rolling(SMOOTH_MONTHS, center=True, min_periods=1).mean()
    return pd.DataFrame(out).rename_axis("month")


def generation_months():
    table = pd.read_csv(GENERATION_MONTHLY_FILE, parse_dates=[0], index_col=0)
    table.index = pd.DatetimeIndex(table.index.values, name=None)
    with xr.open_dataset(config.MONTHLY_INDICES_PATH) as stored:
        data = generation.prepare_data(stored, table)
    flags = pd.DataFrame({name: mask.astype(int) for name, mask in data["event_masks"].items()}).assign(Normal=data["normal"].astype(int))
    return data["mix_pct_sm"].join(flags).rename_axis("month")


def region_months():
    consumption = regional_inputs()
    with xr.open_dataset(config.MONTHLY_INDICES_PATH) as stored:
        data = regional.prepare_data(stored, *consumption)
    parts = [data[key][data["regions_order"]].rename_axis(index="month", columns="region").stack().rename("value").reset_index().assign(series=name) for name, key in REGION_SERIES.items()]
    return pd.concat(parts, ignore_index=True)


def regional_inputs():
    from componergy.download.boundaries import get_california_counties
    from componergy.download.climate_regions import get_california_climate_regions
    from componergy.preprocessing.consumption_cec import load_raw_consumption

    regions = get_california_climate_regions()
    return load_raw_consumption(COUNTY_CONSUMPTION_XLSX), regions, build_county_to_region_map(get_california_counties(), regions)


def build(name):
    if name == "cells":
        atomic.write_csv(cell_shares(), config.F1_MONTHLY_PATHS[name])
    elif name == "mix":
        atomic.write_csv(generation_months(), config.F1_MONTHLY_PATHS[name])
    else:
        atomic.write_csv(region_months(), config.F1_MONTHLY_PATHS[name], index=False)


def monthly(name):
    path = config.F1_MONTHLY_PATHS[name]
    if not path.exists():
        build(name)
    return pd.read_csv(path, parse_dates=["month"])


def cells_gap(table):
    logged = old_log("figure_01/figure_01_trend.json")
    gaps = [abs(table[name].agg(kind) - logged[key][f"{kind}_fraction"]) for name, key in FOOTPRINT_KEYS.items() for kind in ("mean", "max")]
    return float(max(gaps))


def mix_gap(table):
    shares = table.set_index("month")[list(SOURCES)]
    flags = table.set_index("month")[[*EVENTS, "Normal"]].astype(bool)
    scaled = (shares - shares.mean()) / shares.std(ddof=0)
    found = compute_composite_table(scaled, {name: flags[name] for name in EVENTS}, flags["Normal"])
    stored = old("generation").query("Mode == 'total_share'").set_index(["Event", "Source"])
    found = found.set_index(["Event", "Source"])
    return float(max((found[column] - stored[column]).abs().max() for column in ("Mean_event", "Mean_normal", "N_event")))


def regions_gap(table):
    data = {REGION_SERIES[name]: part.pivot(index="month", columns="region", values="value") for name, part in table.groupby("series")}
    data["regions_order"] = list(data["sti_z"].columns)
    found = regional.compute_dominance_and_lag_summary(data, adjusted=False, method="ols_naive").set_index(["Region", "Driver"])
    stored = old("lags").set_index(["Region", "Driver"])
    return float(np.nanmax([(found[column] - stored[column]).abs().max() for column in ("slope", "r2", "lag")]))
