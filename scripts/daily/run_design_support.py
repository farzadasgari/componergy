import hashlib
import json

import numpy as np
import pandas as pd

from componergy.daily import config
from componergy.daily.data import atomic

COLUMNS = ["date", "H1", "D1", "D5"]
EARLIER_YEARS = tuple(range(2018, 2026))
ALL_YEARS = (*EARLIER_YEARS, config.HOLDOUT_YEAR)


def sha256_of(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_indices():
    frame = pd.read_csv(config.INDICES_DAILY_PATH, usecols=COLUMNS, parse_dates=["date"])
    return frame.set_index("date").sort_index()


def load_thresholds():
    return json.loads(config.INDICES_PARAMS_PATH.read_text(encoding="utf-8"))["thresholds"]


def season_of(frame, year):
    return frame[(frame.index.year == year) & config.season_mask(frame.index)]


def summer_table(frame, name, heat_level, dry_level, years):
    rows = []
    for year in years:
        season = season_of(frame, year)
        hot = season["H1"] >= heat_level
        dry = season[name] >= dry_level
        rows.append(
            {
                "year": year,
                "days_with_values": int(season[["H1", name]].notna().all(axis=1).sum()),
                f"mean_{name}": float(season[name].mean()),
                "days_H1_ge_p95": int(hot.sum()),
                f"days_{name}_ge_p90": int(dry.sum()),
                "days_both": int((hot & dry).sum()),
            }
        )
    return pd.DataFrame(rows)


def trend_fit(years, values):
    design = np.column_stack([np.ones(len(years)), np.asarray(years, dtype=float) - np.mean(years)])
    values = np.asarray(values, dtype=float)
    residual = values - design @ np.linalg.lstsq(design, values, rcond=None)[0]
    r2 = 1.0 - float(residual @ residual) / float(((values - values.mean()) ** 2).sum())
    return {"r2": r2, "variance_inflation": 1.0 / (1.0 - r2), "residual": residual}


def leverage(values):
    centred = np.asarray(values, dtype=float) - np.mean(values)
    return 1.0 / len(centred) + centred**2 / float(centred @ centred)


def partial_leverage(years, values):
    residual = trend_fit(years, values)["residual"]
    return residual**2 / float(residual @ residual)


def with_leverage(table, name, years):
    part = table[table["year"].isin(years)]
    means = part[f"mean_{name}"].to_numpy()
    label = f"{years[0]}_{years[-1]}"
    table.loc[part.index, f"leverage_{label}"] = leverage(means)
    table.loc[part.index, f"leverage_after_trend_{label}"] = partial_leverage(list(years), means)
    return table


def trend_row(table, name, years):
    part = table[table["year"].isin(years)]
    fit = trend_fit(list(years), part[f"mean_{name}"].to_numpy())
    return {
        "series": f"summer mean {name}",
        "first_year": years[0],
        "last_year": years[-1],
        "summers": len(years),
        "r2_on_linear_year": fit["r2"],
        "variance_inflation": fit["variance_inflation"],
    }


def typical_row(table, name):
    means = table.set_index("year")[f"mean_{name}"]
    low, high = np.quantile(means.loc[list(EARLIER_YEARS)], [config.TYPICAL_LOW_PCT, config.TYPICAL_HIGH_PCT])
    value = float(means.loc[config.HOLDOUT_YEAR])
    return {
        "series": f"summer mean {name}",
        "p25_2018_2025": float(low),
        "p75_2018_2025": float(high),
        "value_2026": value,
        "outside_p25_p75": bool(value < low or value > high),
    }


def build(frame, thresholds):
    heat = thresholds["H1_p95"]
    d1 = summer_table(frame, "D1", heat, thresholds["D1_p90"], ALL_YEARS)
    d1 = with_leverage(d1, "D1", EARLIER_YEARS)
    d1 = with_leverage(d1, "D1", ALL_YEARS)
    d5 = summer_table(frame, "D5", heat, thresholds["D5_p90"], EARLIER_YEARS)
    d5 = with_leverage(d5, "D5", EARLIER_YEARS)
    trend = pd.DataFrame([trend_row(d1, "D1", EARLIER_YEARS), trend_row(d1, "D1", ALL_YEARS), trend_row(d5, "D5", EARLIER_YEARS)])
    typical = pd.DataFrame([typical_row(d1, "D1")])
    return {"D1": d1, "D5": d5, "trend": trend, "typical": typical}


def run():
    config.ensure_dirs()
    thresholds = load_thresholds()
    tables = build(load_indices(), thresholds)
    paths = {
        "D1": config.DESIGN_SUMMERS_D1_PATH,
        "D5": config.DESIGN_SUMMERS_D5_PATH,
        "trend": config.DESIGN_TREND_PATH,
        "typical": config.DESIGN_TYPICAL_PATH,
    }
    for name, path in paths.items():
        atomic.write_csv(tables[name], path, index=False)
    log = {
        "thresholds": {key: thresholds[key] for key in ("H1_p95", "D1_p90", "D5_p90")},
        "input_sha256": {p.name: sha256_of(p) for p in (config.INDICES_DAILY_PATH, config.INDICES_PARAMS_PATH)},
        "table_sha256": {path.name: sha256_of(path) for path in paths.values()},
    }
    atomic.write_text(json.dumps(log, indent=1) + "\n", config.DESIGN_LOG)
    return tables, log


def main():
    tables, log = run()
    print(f"[thresholds] {json.dumps(log['thresholds'])}")
    for title, name in (("D1 by summer", "D1"), ("D5 by summer", "D5"), ("Q1 linear trend", "trend"), ("Q3 2026 against 2018-2025", "typical")):
        print(f"[{title}]")
        print(tables[name].to_string(index=False, float_format=lambda x: f"{x:.3f}", na_rep=""))


if __name__ == "__main__":
    main()
