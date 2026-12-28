import argparse
import hashlib
import json
import time

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from componergy.daily import config
from componergy.daily.data import atomic, caiso_fuel, eia930, outcomes
from componergy.daily.models import main_results, paper_numbers
from scripts.daily import run_main_results

KINDS = ("fuelsource", "demand")
CAISO_HOST = "www.caiso.com"
HOURLY_COLUMNS = ("wind", "small_hydro", "large_hydro", "coal", "natural_gas", "batteries", "imports", "r_caiso_mw", "closure_caiso_mw")
EVENING_OUTCOMES = ("O2", "O4", "O5", "O6")
KEPT_PRODUCTS = (config.OUTCOMES_DAILY_PATH, config.CONTROLS_DAILY_PATH, config.CAISO_HOURLY_PATH, config.CAISO_R_PATH, config.CAISO_DEMAND_PATH, config.EIA930_CISO_PATH)
VERSION_MONTHS = ("202606", "202607", "202608", "202609")
YEAR_STYLE = {2024: ("#84b9f3", "o", -0.24), 2025: ("#338ced", "s", 0.0), 2026: ("#0f4a96", "^", 0.24)}
RULES = {
    "P-a": "point estimate at least 0.8",
    "P-b": "point estimate between -1000 and 1000 MW",
    "P-c": "class of O5, linear era term, 2018-2026, is additive",
    "P-d": "point estimate of the mean over hours 19, 20 and 21 below 0",
}


class SummerGate(caiso_fuel.Gate):
    def __init__(self, user_agent, **options):
        super().__init__(user_agent, log_path=config.V26_DOWNLOAD_LOG, **options)
        self.hosts = {}

    def _save(self):
        eia930.write_json(self.hosts, config.V26_ROBOTS_LOG)


def summer_days():
    return [stamp.date() for stamp in pd.date_range(config.V26_FIRST, config.V26_LAST, freq="D")]


def sha256_of(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require_predictions():
    if sha256_of(config.V26_PREDICTIONS_PATH) != config.V26_PREDICTIONS_SHA256:
        raise caiso_fuel.Stop("the predictions file differs from the committed text")


def check_all_urls(gate, days):
    urls = [caiso_fuel.history_url(day, kind) for kind in KINDS for day in days]
    urls += [eia930.url_of(name) for name in eia930.RELEASED_FILES]
    blocked = [url for url in urls if not gate.decide(url)["allowed"]]
    if blocked:
        raise caiso_fuel.Stop(f"robots.txt disallows {len(blocked)} of {len(urls)} URLs, first {blocked[0]}")
    return len(urls)


def record_missing(day, kind, error):
    log = eia930.read_json(config.V26_DOWNLOAD_LOG)
    log.setdefault("missing", {}).setdefault(kind, {})[day.isoformat()] = {"status": error.status, "reason": str(error)}
    eia930.write_json(log, config.V26_DOWNLOAD_LOG)


def download(days=None, environ=None, session=None, sleep=time.sleep, progress=print):
    require_predictions()
    config.ensure_dirs()
    days = summer_days() if days is None else days
    with eia930.release_summer_2026():
        gate = SummerGate(caiso_fuel.user_agent_from_env(environ), session=session, sleep=sleep)
        progress(f"[robots] {check_all_urls(gate, days)} URLs checked, all allowed")
        for kind in KINDS:
            cached = caiso_fuel._cached_days(days, kind)
            pending = [day for day in days if day not in cached]
            for done, day in enumerate(pending, start=1):
                try:
                    caiso_fuel._fetch_with_retries(gate, day, sleep, kind)
                except caiso_fuel.Missing as error:
                    record_missing(day, kind, error)
                if done % 20 == 0 or done == len(pending):
                    progress(f"[caiso] {kind}: {done}/{len(pending)}, last {day.isoformat()}")
        for name in eia930.RELEASED_FILES:
            if eia930.is_cached(name):
                continue
            before = len(gate.client.requests)
            robots_record = {"text": gate.hosts[eia930.HOST]["text"]}
            try:
                entry = eia930.download_one(name, gate.client, robots_record)
            finally:
                log = eia930.read_json(config.V26_DOWNLOAD_LOG)
                log.setdefault("requests", []).extend(dict(r) for r in gate.client.requests[before:])
                eia930.write_json(log, config.V26_DOWNLOAD_LOG)
            progress(f"[eia] {name}: {entry['bytes']} bytes")
        present = {kind: len(caiso_fuel._cached_days(days, kind)) for kind in KINDS}
    return {"requests": len(gate.client.requests), "days": len(days), "present": present}


def summer_rows(chunk, roles, first, last):
    rows = chunk[chunk[roles["ba_code"]] == eia930.CISO_CODE]
    dates = eia930.local_dates(rows, roles)
    return rows[(dates >= pd.Timestamp(first)) & (dates <= pd.Timestamp(last))]


def extract_eia():
    old = list(pd.read_csv(config.EIA930_CISO_PATH, nrows=0).columns)
    parts, seen = [], []
    for name in eia930.RELEASED_FILES:
        _, columns = eia930.read_header(name)
        roles = eia930.resolve_file(columns)
        eia930.check_required_roles({name: roles})
        seen += [c for c in columns if c not in seen]
        with eia930._chunks(name, columns) as reader:
            parts += [summer_rows(chunk, roles, config.V26_FIRST, config.V26_LAST) for chunk in reader]
    new = [c for c in seen if c not in old]
    table = pd.concat(parts, ignore_index=True).reindex(columns=old + new, fill_value="").fillna("")
    atomic.write_csv(table, config.V26_EIA_PATH, index=False)
    _, last_columns = eia930.read_header(eia930.ALLOWLIST[-1])
    return {"rows": len(table), "new_columns": [c for c in seen if c not in last_columns], "lost_columns": [c for c in last_columns if c not in seen]}


def build_hourly(days):
    present = {kind: sorted(caiso_fuel._cached_days(days, kind)) for kind in KINDS}
    fuel, info = caiso_fuel.build_hourly(present["fuelsource"])
    demand, demand_headers = caiso_fuel.build_demand(present["demand"])
    table = fuel.drop(columns="n_5min").join(caiso_fuel.caiso_r(fuel, demand)).join(demand["demand"].rename("demand_mw"), how="outer").round(3)
    return table, {"present": {k: len(v) for k, v in present.items()}, "fuel_headers": sorted(info["columns"].unique()), "demand_headers": demand_headers}


def write_hourly(table, path):
    stored = table.copy()
    stored.insert(0, "utc_time", table.index.strftime("%Y-%m-%d %H:%M"))
    atomic.write_csv(stored, path, index=False)


def wind_series(eia, solar):
    periods = caiso_fuel.periods_of(caiso_fuel.daily_shift(eia["solar"], solar, eia["date"]))
    return outcomes.restamp(eia["wind"], eia["date"], periods), [{"first_day": str(p["first_day"].date()), "shift": int(p["shift"])} for p in periods]


def build_outcomes(hourly_path, eia_path, days):
    stored = pd.read_csv(hourly_path, parse_dates=["utc_time"]).set_index("utc_time").sort_index()
    caiso = stored[list(HOURLY_COLUMNS)]
    paired, _ = outcomes.demand_forecast_hourly(days)
    wind, periods = wind_series(caiso_fuel.eia_table(eia_path), stored["solar"])
    blank = pd.Series(np.nan, index=caiso.index)
    table, _ = outcomes.build_outcomes(caiso, stored["demand_mw"], blank, wind, paired["demand"] - paired["forecast"], pd.DatetimeIndex(days))
    clock = outcomes.clock_check(paired["demand"], paired["forecast"])
    return table.drop(columns="O1_eia"), clock, periods


def gate_numbers(table, clock, days):
    year = pd.Timestamp(days[0]).year
    valid = table[list(EVENING_OUTCOMES)].notna().all(axis=1)
    numbers = {
        "days": len(table),
        "valid_evenings": int(valid.sum()),
        "days_with_value": {name: int(table[name].notna().sum()) for name in main_results.OUTCOMES},
        "clock_shift": clock[year]["best_shift"],
        "clock_correlations": {str(k): v for k, v in clock[year]["r"].items()},
        "median_abs_evening_closure_mw": float(table["closure_evening"].abs().median()),
        "share_closure_under_500_mw": float((table["closure_evening"].abs() < 500).mean()),
        "identity": outcomes.identity_check(table),
        "supply_identity": outcomes.supply_identity_check(table),
    }
    checks = {
        "valid evenings at least 116": numbers["valid_evenings"] >= config.V26_MIN_EVENINGS,
        "forecast clock shift 0": numbers["clock_shift"] == 0,
        "median absolute evening closure at most 700 MW": numbers["median_abs_evening_closure_mw"] <= config.V26_MAX_CLOSURE_MW,
    }
    return numbers, checks


def header_changes(headers, earlier):
    names = {kind: {c for line in lines for c in line.split("|")} for kind, lines in headers.items()}
    before = {kind: {c for line in lines for c in line.split("|")} for kind, lines in earlier.items()}
    return {kind: {"new": sorted(names[kind] - before[kind]), "lost": sorted(before[kind] - names[kind]), "variants": len(headers[kind])} for kind in headers}


def earlier_headers(year=2025):
    days = [stamp.date() for stamp in pd.date_range(f"{year}-06-01", f"{year}-09-30", freq="D")]
    out = {}
    for kind in KINDS:
        lines = {"|".join(caiso_fuel.read_day(caiso_fuel.raw_path(day, kind))[1].columns) for day in caiso_fuel._cached_days(days, kind)}
        out[kind] = sorted(lines)
    return out


def climate_vintage():
    folder = config.DATA_RAW / "climate_new"
    return {month: (folder / f"ncdd-{month}-version.txt").read_text(encoding="utf-8").split("\n")[:4] for month in VERSION_MONTHS}


def product_hashes():
    return {path.name: sha256_of(path) for path in KEPT_PRODUCTS}


def run_gate():
    require_predictions()
    before = product_hashes()
    days = summer_days()
    with eia930.release_summer_2026():
        eia = extract_eia()
        hourly, detail = build_hourly(days)
        write_hourly(hourly, config.V26_HOURLY_PATH)
        table, clock, periods = build_outcomes(config.V26_HOURLY_PATH, config.V26_EIA_PATH, days)
    stored = table.copy()
    stored.insert(0, "date", table.index.strftime("%Y-%m-%d"))
    atomic.write_csv(stored, config.V26_OUTCOMES_PATH, index=False)
    numbers, checks = gate_numbers(table, clock, days)
    after = product_hashes()
    if before != after:
        raise caiso_fuel.Stop("a 2018-2025 product changed")
    log = {
        "passed": all(checks.values()),
        "checks": checks,
        "numbers": numbers,
        "present": detail["present"],
        "columns": header_changes({"fuelsource": detail["fuel_headers"], "demand": detail["demand_headers"]}, earlier_headers()),
        "eia": {**eia, "fuel_clock_periods": periods},
        "climate_vintage": climate_vintage(),
        "product_sha256": after,
        "outcomes_sha256": sha256_of(config.V26_OUTCOMES_PATH),
        "hourly_sha256": sha256_of(config.V26_HOURLY_PATH),
    }
    eia930.write_json(log, config.V26_GATE_LOG)
    return log


def combined_frame():
    climate = main_results.load_climate(config.HOLDOUT_YEAR)
    levels = main_results.baseline(climate)
    first = main_results.load_frame(climate)
    added = main_results.read_dated(config.V26_OUTCOMES_PATH, main_results.OUTCOMES)
    added = added.join(main_results.read_dated(config.CONTROLS_DAILY_PATH, main_results.CONTROLS)).join(climate)
    if added[[*main_results.CONTROLS, *climate.columns]].isna().any().any():
        raise ValueError("a 2026 day has no climate or control value")
    stored = pd.read_csv(config.V26_HOURLY_PATH)
    hours = main_results.hourly_sources(stored[["utc_time", "imports", "batteries"]], stored[["utc_time", "r_caiso_mw"]])
    frame = pd.concat([first, added[first.columns]])
    return frame, pd.concat([main_results.load_hours(), hours], ignore_index=True), levels


def block_interval(x, target, y, index, draws):
    values = main_results.bootstrap(x, target, y, index, draws)[:, 0, :]
    return (target @ main_results.coefficient_map(x) @ y)[0], values


def predictions(frame, hours, levels, interaction, draws=config.R1_BOOTSTRAP_DRAWS):
    season = frame[frame.index.year == config.HOLDOUT_YEAR]
    rows = season[season[list(EVENING_OUTCOMES)].notna().all(axis=1)]
    x, target = main_results.pooled_heat_design(rows, levels)
    value, drawn = block_interval(x, target, rows[["O5", "O2", "O6"]].to_numpy(dtype=float), rows.index, draws)
    share = drawn[:, 1] / drawn[:, 0]
    late = main_results.hour_mean(hours, "batteries", config.V26_LATE_HOURS, season.index)
    late_rows = season[late.notna()]
    late_x, late_target = main_results.pooled_heat_design(late_rows, levels)
    late_value, late_drawn = block_interval(late_x, late_target, late[late.notna()].to_numpy(dtype=float)[:, None], late_rows.index, draws)
    additive = interaction[(interaction["outcome"] == "O5") & (interaction["era"] == "linear")].iloc[0]
    low, high = np.quantile(drawn, [0.025, 0.975], axis=0)
    found = [
        ("P-a", "gas and unassigned share of the heat contrast", value[1] / value[0], *np.quantile(share, [0.025, 0.975]), value[1] / value[0] >= config.V26_SHARE_LIMIT, len(rows)),
        ("P-b", "battery heat contrast, MW", value[2], low[2], high[2], abs(value[2]) <= config.V26_BATTERY_LIMIT_MW, len(rows)),
        ("P-c", "X_obs on O5, 2018-2026, MW", additive["x_obs_mw"], additive["low"], additive["high"], additive["class"] == "additive", int(frame["O5"].notna().sum())),
        ("P-d", "battery heat contrast, mean of hours 19 to 21, MW", late_value[0], *np.quantile(late_drawn[:, 0], [0.025, 0.975]), late_value[0] < 0, len(late_rows)),
    ]
    table = pd.DataFrame(found, columns=["prediction", "quantity", "value", "low", "high", "met", "days"])
    table["met"] = np.where(table["met"].astype(bool), "met", "not met")
    table["rule"] = table["prediction"].map(RULES)
    parts = pd.DataFrame({"outcome": ["O5", "O2", "O6"], "contrast_mw": value, "low": low, "high": high})
    return table, parts


def beside(new, name, keys):
    old = pd.read_csv(config.R1_TABLE_PATHS[name])
    return new.merge(old, on=keys, how="left", suffixes=("", "_2018_2025"))


def analyse(frame, hours, levels, draws=config.R1_BOOTSTRAP_DRAWS):
    tables = {}
    summers, means, changes = main_results.heat_tables(frame, levels)
    tables["w1_t1_summers"] = beside(summers, "t1_summers", ["outcome", "year"])
    tables["w1_t1_mean"] = beside(means, "t1_mean", ["outcome"])
    earlier = config.R1_YEARS[-1] - config.R1_YEARS[0]
    changes = changes.assign(change_over_7_years=changes["change"] * earlier / (config.HOLDOUT_YEAR - config.R1_YEARS[0]))
    tables["w1_t2_change"] = beside(changes, "t2_change", ["outcome"])
    tables["w1_t3_levels"] = beside(main_results.level_table(frame), "t3_levels", ["outcome", "days", "year"])
    interaction, dropped, multiplier = main_results.interaction_tables(frame, levels)
    tables["w1_t4_interaction"] = beside(interaction, "t4_interaction", ["outcome", "era"])
    tables["w1_t4_leave_one_out"] = beside(dropped, "t4_leave_one_out", ["outcome", "left_out"])
    dryness, left = main_results.dryness_tables(frame, levels)
    tables["w1_t5_dryness"] = beside(dryness, "t5_dryness", ["outcome", "model"])
    tables["w1_t5_leave_one_out"] = beside(left, "t5_leave_one_out", ["outcome", "model", "left_out"])
    tables["w2_predictions"], tables["w2_contrasts_2026"] = predictions(frame, hours, levels, interaction, draws)
    tables["w3_hours"] = pd.concat([main_results.hour_table(frame, hours, levels, draws, (year,)).assign(year=year) for year in config.V26_HOUR_YEARS], ignore_index=True)
    tables["w4_robustness"], tables["w4_summers"] = main_results.robustness_tables(frame, hours, levels)
    tables["f1_data"] = main_results.figure_table(frame, levels, draws)
    return tables, multiplier


def draw_summers(table):
    figure = run_main_results.draw_figure(table)
    for axis in figure.axes:
        axis.axvspan(config.HOLDOUT_YEAR - 0.5, config.HOLDOUT_YEAR + 0.5, color="#efefef", linewidth=0, zorder=0)
        axis.set_xticks(config.V26_YEARS)
        axis.tick_params(axis="x", labelsize=7.5)
    return figure


def draw_hours(table):
    with plt.rc_context(run_main_results.RC):
        figure, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), sharex=True, layout="constrained")
        for axis, source, title in zip(axes, ("gas", "batteries"), ("(a) Gas and unassigned supply", "(b) Batteries")):
            for year, (color, marker, offset) in YEAR_STYLE.items():
                rows = table[(table["source"] == source) & (table["year"] == year)].sort_values("hour")
                place = rows["hour"] + offset
                axis.vlines(place, rows["low"] / 1000, rows["high"] / 1000, color=color, linewidth=1.1)
                axis.plot(place, rows["contrast_mw"] / 1000, color=color, marker=marker, markersize=3.8, linewidth=1.0, label=str(year))
            axis.axhline(0, color=run_main_results.MUTED, linewidth=0.8)
            axis.set_title(title, loc="left", fontsize=9.5)
            axis.set_xlabel("Hour starting, local time")
            axis.set_ylabel("GW, 33.86 °C against 29.15 °C")
            axis.set_xticks(config.R1_HOURS)
            axis.grid(axis="y", color="#e4e4e4", linewidth=0.6)
            axis.set_axisbelow(True)
            axis.spines[["top", "right"]].set_visible(False)
        figure.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=3, frameon=False)
    return figure


def save_figure(figure, paths):
    for kind, path in paths.items():
        tmp_path = path.with_name(path.name + ".tmp")
        options = {"metadata": {"CreationDate": None}} if kind == "pdf" else {"dpi": 300}
        figure.savefig(tmp_path, format=kind, **options)
        tmp_path.replace(path)
    plt.close(figure)


def table_path(name):
    return config.OUT_TABLES / f"v26_{name}.csv"


def read_gate():
    if not config.V26_GATE_LOG.exists() and not config.REL_CHECKS_PATH.exists():
        return {}
    return paper_numbers.read_log(config.V26_GATE_LOG, "gate")


def run_results():
    gate = read_gate()
    if not gate.get("passed"):
        raise caiso_fuel.Stop("the gate has not passed; no 2026 heat contrast is computed")
    if gate["outcomes_sha256"] != sha256_of(config.V26_OUTCOMES_PATH) or gate["hourly_sha256"] != sha256_of(config.V26_HOURLY_PATH):
        raise caiso_fuel.Stop("the 2026 products changed after the gate")
    frame, hours, levels = combined_frame()
    checks = main_results.checks(frame, hours)
    tables, multiplier = analyse(frame, hours, levels)
    for name, table in tables.items():
        atomic.write_csv(table, table_path(name), index=False, float_format="%.6f")
    save_figure(draw_summers(tables["f1_data"]), config.V26_FIGURE_PATHS["f1_shift_to_batteries"])
    save_figure(draw_hours(tables["w3_hours"]), config.V26_FIGURE_PATHS["f2_contrast_by_hour"])
    log = {"levels": levels, "checks": checks, "days": len(frame), "factor": multiplier, "table_sha256": {name: sha256_of(table_path(name)) for name in tables}}
    atomic.write_text(json.dumps(log, indent=1) + "\n", config.V26_RESULTS_LOG)
    return tables, log


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("download", "gate", "results"), required=True)
    phase = parser.parse_args(argv).phase
    try:
        if phase == "download":
            print(f"[done] {json.dumps(download(progress=lambda line: print(line, flush=True)))}")
        elif phase == "gate":
            log = run_gate()
            print(json.dumps({k: v for k, v in log.items() if not k.endswith("sha256")}, indent=1))
            print(f"[gate] {'PASS' if log['passed'] else 'FAIL, stop'}")
        else:
            tables, log = run_results()
            for name, table in tables.items():
                print(f"[{name}]")
                print(table.to_string(index=False, float_format="{:.3f}".format))
            print(json.dumps({k: v for k, v in log.items() if k != "table_sha256"}))
    except (caiso_fuel.Stop, eia930.Stop) as stop:
        print(f"[STOP] {stop}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
