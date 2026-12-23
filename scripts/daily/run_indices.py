import argparse
import datetime
import importlib.metadata
import json
import multiprocessing
import os
import platform
import resource
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats

from componergy.daily import config
from componergy.daily.data import atomic, climate_source, weights
from componergy.daily.indices import aggregate, dryness, heat, reservoir, scdhi

MAIN_COLUMNS = ["H1", "H2", "H3", "H4", "H5", "H3_194", "D1", "D2", "D3", "D4", "D5", "D5_lag2", "SCDHI", "P_D", "WB_D"]
STANDARDIZED = ["H5", "D1", "D2", "D3", "D4", "D5", "D5_lag2", "SCDHI"]
JUDGED = ["H5", "D1", "D2", "D3", "D4"]
FITTED = ["H5", "D1", "D2", "D3", "D4", "D5", "D5_lag2", "SCDHI"]
PRODUCTS = (
    config.INDICES_DAILY_PATH,
    config.INDICES_RB_PATH,
    config.INDICES_PARAMS_PATH,
    config.INDICES_SUMMARY_PATH,
    config.INDICES_FIGURE_PATH,
)
FORBIDDEN_MODULES = ("caiso", "eia930", "outcomes", "controls", "gasprice", "eia860")
MEAN_LIMIT = 0.05
SD_RANGE = (0.95, 1.05)
EXTREME = 3.5
MEMORY_LIMIT_GB = 8.0
CHUNK_MONTHS = 120
LINE_COLOR = "#2a78d6"
SHADE_COLOR = "#e7e6e2"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
PANELS = (
    ("H1", "H1: population-weighted daily Tmax (°C)"),
    ("D1", "D1: minus SPI, 365-day precipitation (higher = drier)"),
    ("D5", "D5: reservoir storage deficit (higher = drier)"),
    ("SCDHI", "SCDHI: compound hot-and-dry index (lower = more severe)"),
)


def plain(value):
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return [plain(v) for v in value.tolist()]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_json(payload, path):
    atomic.write_text(json.dumps(plain(payload), indent=1, sort_keys=True, allow_nan=False) + "\n", path)


def scdhi_params(records):
    return {
        "family": [r["family"] for r in records],
        "params": [r["params"] for r in records],
        "aic": [r["aic"] for r in records],
        "n": [r["n"] for r in records],
    }


def series_block(frame, pools, same_day, targets, executor):
    columns, params = heat.heat_indices(frame["H1"], frame["H2"], pools, targets)
    records = None
    if "P_D" in frame:
        dry, dry_params, _ = dryness.dryness_indices(frame["P_D"], frame["WB_D"], pools, same_day, targets)
        columns.update(dry)
        columns["P_D"], columns["WB_D"] = frame["P_D"], frame["WB_D"]
        mapper = lambda function, *jobs: executor.map(function, *jobs, chunksize=4)
        columns["SCDHI"], records = scdhi.scdhi_series(columns["H5"], -columns["D2"], pools, targets, mapper)
    fitted = {"H5": params}
    if records is not None:
        fitted.update(dry_params)
        fitted["SCDHI"] = scdhi_params(records)
    return columns, fitted, records


def cell_standardized(store, cell_weights, dates, executor):
    jobs = []
    for index, part in enumerate(store.slices):
        jobs.append(executor.submit(dryness.standardize_cell_chunk, store.path("p", index), store.path("wb", index), cell_weights[part], dates))
    totals = {name: 0.0 for name in dryness.INDEX_SOURCES}
    counts = {}
    for number, job in enumerate(jobs):
        sums, chunk_counts = job.result()
        for name in totals:
            totals[name] = totals[name] + sums[name]
        for key, value in chunk_counts.items():
            counts[key] = counts.get(key, 0) + value
        print(f"[cells] chunk {number + 1}/{len(jobs)}", flush=True)
    return totals, counts


def summary_table(frame, dates, baselines):
    rows = []
    for name in frame.columns:
        values = frame[name].to_numpy()
        base = values[baselines.get(name, baselines["default"])]
        finite = base[np.isfinite(base)]
        rows.append(
            {
                "index": name,
                "baseline_mean": finite.mean(),
                "baseline_sd": finite.std(ddof=1),
                "baseline_skew": stats.skew(finite, bias=False),
                "baseline_share_missing": 1.0 - finite.size / base.size,
                "record_share_missing": float(np.isnan(values).mean()),
            }
        )
    return pd.DataFrame(rows)


def thresholds(frame, baselines, months):
    specs = (("H1_p95", "H1", config.HEAT_REF_PCT), ("D1_p90", "D1", config.DRYNESS_REF_PCT), ("D5_p90", "D5", config.DRYNESS_REF_PCT), ("SCDHI_p10", "SCDHI", scdhi.COMPOUND_PCT))
    season, every_day = {}, {}
    summer = np.isin(months, config.SEASON_MONTHS)
    for label, name, level in specs:
        mask = baselines.get(name, baselines["default"])
        values = frame[name].to_numpy()
        season[label] = float(np.nanquantile(values[mask & summer], level))
        every_day[label] = float(np.nanquantile(values[mask], level))
    return season, every_day


def save_figure(frame, dates, path):
    window = dates >= pd.Timestamp("2015-01-01")
    fig, axes = plt.subplots(len(PANELS), 1, figsize=(14, 11), sharex=True)
    for ax, (name, title) in zip(axes, PANELS):
        for year in range(2015, config.HOLDOUT_YEAR + 1):
            ax.axvspan(pd.Timestamp(year, 6, 1), pd.Timestamp(year, 9, 30), color=SHADE_COLOR, linewidth=0, zorder=0)
        ax.plot(dates[window], frame[name].to_numpy()[window], color=LINE_COLOR, linewidth=0.8, zorder=2)
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.tick_params(colors=INK_SECONDARY, labelsize=9)
        ax.grid(axis="y", color="#d9d8d4", linewidth=0.5, zorder=1)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#b5b4af")
    axes[-1].set_xlim(pd.Timestamp("2015-01-01"), pd.Timestamp(config.HOLDOUT_END))
    fig.text(0.01, 0.005, "Shaded: June to September. D5 ends where the storage record ends.", fontsize=9, color=INK_SECONDARY)
    fig.tight_layout(rect=(0, 0.015, 1, 1))
    tmp = path.with_name(path.name + ".tmp")
    fig.savefig(tmp, format="png", dpi=150)
    plt.close(fig)
    os.replace(tmp, path)


def monthly_weighted(path, variable, weight_values, lat, lon):
    support = weight_values > 0
    with xr.open_dataset(path) as ds:
        if not (np.array_equal(ds["lat"].values, lat) and np.array_equal(ds["lon"].values, lon)):
            raise ValueError(f"{path.name}: grid differs from the weights grid")
        times = pd.DatetimeIndex(ds["time"].values)
        out = np.full(times.size, np.nan)
        for start in range(0, times.size, CHUNK_MONTHS):
            block = ds[variable].isel(time=slice(start, start + CHUNK_MONTHS)).values
            out[start : start + CHUNK_MONTHS] = block[:, support] @ weight_values[support]
    return pd.Series(out, index=times)


def compare_monthly(daily, monthly):
    difference = (daily.reindex(monthly.index) - monthly).abs()
    replaced = difference.index.strftime("%Y-%m").isin(climate_source.REPLACED_MONTHS)
    kept = difference[~replaced]
    return {
        "months_compared": int(difference.notna().sum()),
        "months_missing": int(difference.isna().sum()),
        "max_abs_diff": float(difference.max()),
        "max_abs_diff_excluding_replaced": float(kept.max()),
        "month_of_max_excluding_replaced": str(kept.idxmax().date())[:7],
        "replaced_month_diffs": {str(k.date())[:7]: float(v) for k, v in difference[replaced].items()},
    }


def consistency(frame, dates, maps, lat, lon):
    out = {}
    series = frame.set_index(dates)
    if config.MONTHLY_CLIMATE_PATH.exists():
        tmax = monthly_weighted(config.MONTHLY_CLIMATE_PATH, "tmax", maps["W_H"], lat, lon)
        prcp = monthly_weighted(config.MONTHLY_CLIMATE_PATH, "prcp", maps["W_D"], lat, lon)
        out["X1_H1_degC"] = compare_monthly(series["H1"].resample("MS").mean(), tmax)
        out["X1_P_D_mm_month"] = compare_monthly(series["P_D"].resample("MS").sum(), prcp)
    else:
        out["X1"] = "no monthly climate file"
    if config.MONTHLY_INDICES_PATH.exists():
        with xr.open_dataset(config.MONTHLY_INDICES_PATH) as ds:
            names = list(ds.data_vars)
        sapei = monthly_weighted(config.MONTHLY_INDICES_PATH, "sapei_12m", maps["W_D"], lat, lon)
        month_end = series[["D1", "D2"]].resample("MS").last()
        complete = series["P_D"].resample("MS").count() == series["P_D"].resample("MS").size()
        month_end = month_end[complete]
        for name in ("D1", "D2"):
            pair = pd.concat([month_end[name], -sapei], axis=1, keys=["daily", "monthly"]).dropna()
            out[f"X2_{name}_vs_minus_SAPEI12"] = {"spearman": float(stats.spearmanr(pair["daily"], pair["monthly"]).statistic), "months": len(pair)}
        out["X2_SPI12"] = "present" if any(n.startswith("spi") for n in names) else "the monthly pipeline stores no SPI-12"
    else:
        out["X2"] = "no monthly indices file"
    return out


def input_hashes(months):
    hashes = {}
    paths = [climate_source.source_for(year, month)[0] for year, month in months]
    paths += [weights.WEIGHTS_PATH, config.CDEC_TOTAL_PATH, config.CDEC_BASELINE_PATH]
    for path in paths:
        path = Path(path)
        hashes[path.resolve().relative_to(config.REPO_ROOT).as_posix()] = weights.sha256_of(path)
    return hashes


def library_versions():
    names = ("numpy", "pandas", "scipy", "xarray", "netCDF4", "matplotlib")
    return {"python": platform.python_version(), **{n: importlib.metadata.version(n) for n in names}}


def peak_memory_gb(workers):
    parent = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    child = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    return {"parent_gb": parent / 1024**2, "largest_worker_gb": child / 1024**2, "upper_bound_gb": (parent + workers * child) / 1024**2}


def complete_parameters(params):
    for name in FITTED:
        if name not in params:
            continue
        for key, values in params[name].items():
            if len(values) != aggregate.N_CALENDAR_DAYS:
                return False
            if isinstance(values, np.ndarray) and not np.isfinite(values).all():
                return False
    return True


def acceptance(context):
    frame, dates, summary = context["frame"], context["dates"], context["summary"].set_index("index")
    stats_ = context["aggregate_stats"]
    expected = aggregate.daily_dates()
    rows = []
    written = all(p.exists() for p in PRODUCTS)
    rows.append(("A1", written and dates.equals(expected), f"{len(dates)} days, {dates[0].date()} to {dates[-1].date()}"))
    missing = {n: int(frame[n].isna().sum()) for n in ("H1", "H2", "P_D", "WB_D")}
    rows.append(("A2", not any(missing.values()), str(missing)))
    detail, ok = [], True
    for name in JUDGED:
        mean, sd = summary.loc[name, "baseline_mean"], summary.loc[name, "baseline_sd"]
        ok = ok and abs(mean) <= MEAN_LIMIT and SD_RANGE[0] <= sd <= SD_RANGE[1]
        detail.append(f"{name} {mean:+.4f}/{sd:.4f}")
    rows.append(("A3", ok, "; ".join(detail)))
    base = context["baselines"]["default"] & np.isin(np.asarray(dates.month), config.SEASON_MONTHS)
    values = frame["SCDHI"].to_numpy()[base]
    values = values[np.isfinite(values)]
    share = float((values < context["thresholds"]["SCDHI_p10"]).mean())
    rows.append(("A4", abs(share - 0.10) <= 0.005, f"June to September share below p10 {share:.4f}"))
    mean, sd = summary.loc["D5", "baseline_mean"], summary.loc["D5", "baseline_sd"]
    matches = context["d5_missing_matches"]
    rows.append(("A5", abs(mean) <= MEAN_LIMIT and SD_RANGE[0] <= sd <= SD_RANGE[1] and matches, f"mean {mean:+.4f}, sd {sd:.4f}, missing pattern matches {matches}"))
    rows.append(("A6", stats_["n_pet_negative"] == 0, f"negative PET cell-days {stats_['n_pet_negative']} (min {stats_['min_pet']:.4f}), floored at 0: {stats_['n_pet_floored']}; Tmax<Tmin cell-days {stats_['n_tmax_below_tmin']} of {stats_['n_cell_days']} ({stats_['n_tmax_below_tmin_wd']} inside W_D)"))
    complete = all(complete_parameters(p) for p in context["params"].values()) and set(FITTED) <= set(context["params"]["primary"])
    rows.append(("A7", complete, "365 calendar days for every fitted area series (per-cell fits are not stored)"))
    previous = context["previous_hashes"]
    if previous is None:
        rows.append(("A9", None, "first run, nothing to compare"))
    else:
        differing = [Path(p).name for p, h in context["hashes"].items() if previous.get(p) != h]
        rows.append(("A9", not differing, f"differing products: {differing}"))
    memory = context["memory"]
    rows.append(("A10", memory["upper_bound_gb"] < MEMORY_LIMIT_GB, f"upper bound {memory['upper_bound_gb']:.2f} GB (parent {memory['parent_gb']:.2f}, largest worker {memory['largest_worker_gb']:.2f})"))
    loaded = sorted(m for m in sys.modules if m.startswith("componergy") and any(k in m for k in FORBIDDEN_MODULES))
    rows.append(("A13", not loaded, f"outcome modules loaded: {loaded}"))
    rows.append(("A14", True, "X1 and X2 reported below (findings)"))
    return rows


def run(workers):
    config.ensure_dirs()
    previous = {str(p): weights.sha256_of(p) for p in PRODUCTS} if all(p.exists() for p in PRODUCTS) else None
    weight_set = weights.load_weights()
    lat, lon = weight_set["lat"].values, weight_set["lon"].values
    grid_lat, grid_lon = climate_source.grid_axes()
    if not (np.array_equal(lat, grid_lat) and np.array_equal(lon, grid_lon)):
        raise ValueError("weights grid differs from the climate grid")
    land = weight_set["land_mask"].values.astype(bool)
    maps = {name: weight_set[name].values for name in weights.MAPS}
    expected = aggregate.daily_dates()
    months = aggregate.month_list(expected)
    storage = reservoir.load_total_af(config.CDEC_TOTAL_PATH)
    first, last = reservoir.load_baseline(config.CDEC_BASELINE_PATH)
    pools = aggregate.calendar_pools(expected)
    targets = aggregate.calendar_targets(expected)
    same_day = aggregate.same_day_pools(expected)
    cell_weights = maps["W_D"][land]
    cell_weights = cell_weights[cell_weights > 0]

    with tempfile.TemporaryDirectory(prefix="indices_tmp_", dir=config.DATA_PROCESSED) as scratch:
        store = aggregate.CellStore(scratch, cell_weights.size)
        dates, frames, aggregate_stats = aggregate.aggregate_record(months, climate_source.open_month, land, lat, maps, store)
        if not dates.equals(expected):
            raise ValueError("aggregated dates are not the continuous daily record")
        gaps = {f"{label}_{n}": int(np.isnan(v).sum()) for label, f in frames.items() for n, v in f.items() if np.isnan(v).any()}
        if gaps:
            raise ValueError(f"A2 FAIL, missing aggregated values: {gaps}")
        columns, params, records = {}, {}, {}
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=context) as executor:
            for label in aggregate.SERIES_MAPS:
                print(f"[series] {label}", flush=True)
                columns[label], params[label], records[label] = series_block(frames[label], pools, same_day, targets, executor)
            cell_index, cell_counts = cell_standardized(store, cell_weights, dates, executor)

    primary = columns["primary"]
    deficit_missing = {}
    for name, lag in reservoir.LAGS.items():
        primary[name], params["primary"][name] = reservoir.storage_deficit(storage, dates, lag, first, last)
        deficit_missing[name] = reservoir.missing_matches(primary[name], storage, dates, lag)

    frame = pd.DataFrame({name: primary[name] for name in MAIN_COLUMNS})
    rb = {}
    for label in ("RW1", "RW2", "RW3"):
        for name in [n for n in MAIN_COLUMNS if n in columns[label]]:
            rb[f"{name}_{label}"] = columns[label][name]
    for name in dryness.INDEX_SOURCES:
        rb[f"{name}_cell"] = cell_index[name]
    rb = pd.DataFrame(rb)

    baselines = {"default": aggregate.baseline_mask(dates)}
    baselines["D5"] = baselines["D5_lag2"] = aggregate.baseline_mask(dates, first, last)
    summary = summary_table(frame, dates, baselines)
    limits, all_day_limits = thresholds(frame, baselines, np.asarray(dates.month))
    months_array = np.asarray(dates.month)
    extremes = {n: {"record": int((np.abs(frame[n]) > EXTREME).sum()), "baseline": int((np.abs(frame[n][baselines.get(n, baselines['default'])]) > EXTREME).sum())} for n in STANDARDIZED}
    zero_pools = {label: {n: int((params[label][n]["n0"] > 0).sum()) for n in ("D1", "D3")} for label in ("primary", "RW1", "RW2")}
    negative_beta = {label: {n: int((params[label][n]["beta"] < 0).sum()) for n in ("D2", "D4")} for label in ("primary", "RW1", "RW2")}
    families = {label: scdhi.family_summary(records[label]) for label in ("primary", "RW1", "RW2")}

    stamped = dates.strftime("%Y-%m-%d")
    for table, path in ((frame, config.INDICES_DAILY_PATH), (rb, config.INDICES_RB_PATH)):
        table = table.copy()
        table.insert(0, "date", stamped)
        atomic.write_csv(table, path, index=False)
    payload = {
        "climate_baseline": [config.BASELINE_START_YEAR, config.BASELINE_END_YEAR],
        "reservoir_baseline": [first, last],
        "window_days": config.CLIM_WINDOW_DAYS,
        "seed_copula": config.SEED_COPULA,
        "copula_families": list(scdhi.FAMILIES),
        "rotated_gumbel": "Gumbel copula on (u, 1 - v), upper tail in the hot-and-dry corner",
        "series": params,
        "per_cell_parameters": "not stored",
        "thresholds": limits,
        "thresholds_all_days": all_day_limits,
        "threshold_sample": "thresholds: June to September days of the baseline years; thresholds_all_days: every day of the baseline years, not used",
        "short_window_fit": "D3 and D4 are fitted on the same calendar day only, 29 February excluded from the sample and given 28 February parameters",
        "inputs_sha256": input_hashes(months),
        "libraries": library_versions(),
    }
    write_json(payload, config.INDICES_PARAMS_PATH)
    atomic.write_csv(summary, config.INDICES_SUMMARY_PATH, index=False)
    save_figure(frame, dates, config.INDICES_FIGURE_PATH)

    checks = consistency(frame, dates, maps, lat, lon)
    context = {
        "frame": frame,
        "dates": dates,
        "summary": summary,
        "aggregate_stats": aggregate_stats,
        "baselines": baselines,
        "thresholds": limits,
        "d5_missing_matches": all(deficit_missing.values()),
        "params": params,
        "previous_hashes": previous,
        "hashes": {str(p): weights.sha256_of(p) for p in PRODUCTS},
        "memory": peak_memory_gb(workers),
    }
    rows = acceptance(context)
    log = {
        "run_timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "acceptance": [{"id": i, "status": status_of(ok), "detail": d} for i, ok, d in rows],
        "aggregate": aggregate_stats,
        "thresholds_jjas": limits,
        "thresholds_all_days_not_used": all_day_limits,
        "extremes_abs_above_3_5": extremes,
        "pooled_samples_with_zero_sums": zero_pools,
        "calendar_days_with_negative_beta": negative_beta,
        "per_cell_counts": cell_counts,
        "copula_families": families,
        "consistency": checks,
        "memory": context["memory"],
        "product_sha256": {Path(p).name: h for p, h in context["hashes"].items()},
        "missing_in_rb": {n: int(v) for n, v in rb.isna().sum().items()},
        "d5_last_day": str(dates[np.isfinite(frame["D5"].to_numpy())][-1].date()),
        "d5_missing_days_jjas_2001_2025": int((np.isnan(frame["D5"].to_numpy()) & baselines["D5"] & np.isin(months_array, config.SEASON_MONTHS)).sum()),
    }
    write_json(log, config.INDICES_LOG)
    return rows, log, summary


def status_of(ok):
    if ok is None:
        return "FIRST RUN"
    return "PASS" if ok else "FAIL"


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build the S2 part A climate and reservoir indices")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args(argv)
    rows, log, summary = run(args.workers)
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    for key in ("copula_families", "extremes_abs_above_3_5", "pooled_samples_with_zero_sums", "calendar_days_with_negative_beta", "per_cell_counts", "consistency", "thresholds_jjas", "thresholds_all_days_not_used"):
        print(f"[{key}] {json.dumps(plain(log[key]))}")
    for identifier, ok, detail in rows:
        print(f"[acceptance] {identifier} {status_of(ok)}: {detail}")


if __name__ == "__main__":
    main()
