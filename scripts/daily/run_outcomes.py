import datetime
import hashlib
import json
import sys
from pathlib import Path

from componergy.daily import config
from componergy.daily.data import atomic, caiso_fuel, controls, gasprice, outcomes

PRODUCTS = (config.OUTCOMES_DAILY_PATH, config.CONTROLS_DAILY_PATH, config.OUTCOMES_COVERAGE_PATH)
CLIMATE_MODULES = ("componergy.daily.indices.", "componergy.daily.data.climate")


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def required_inputs():
    return (
        config.CAISO_HOURLY_PATH,
        config.CAISO_R_PATH,
        config.CAISO_DEMAND_PATH,
        config.EIA930_CISO_PATH,
        config.CAISO_ALIGNMENT_PATH,
        gasprice.OUT_PATH,
    )


def run():
    config.ensure_dirs()
    for path in required_inputs():
        if not Path(path).exists():
            raise FileNotFoundError(str(path))
    previous = {p.name: sha256_of(p) for p in PRODUCTS} if all(p.exists() for p in PRODUCTS) else None
    sources, clock = outcomes.load_sources()
    days = outcomes.jjas_days()
    table, reasons = outcomes.build_outcomes(days=days, **sources)
    coverage = outcomes.coverage_table(table, reasons)
    control_table = controls.build_controls(controls.read_prices(gasprice.OUT_PATH))

    stored = table.copy()
    stored.insert(0, "date", days.strftime("%Y-%m-%d"))
    atomic.write_csv(stored, config.OUTCOMES_DAILY_PATH, index=False)
    atomic.write_csv(control_table, config.CONTROLS_DAILY_PATH, index=False)
    atomic.write_csv(coverage, config.OUTCOMES_COVERAGE_PATH, index=False)

    hashes = {p.name: sha256_of(p) for p in PRODUCTS}
    log = {
        "run_timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "B2_identity": outcomes.identity_check(table),
        "B2a_median_O5_minus_O5_windEIA_mw": outcomes.wind_difference_by_year(table),
        "B3_share_abs_closure_below_500_mw": outcomes.closure_share_by_year(table),
        "B4_forecast_clock": clock,
        "B5_gas_gaps": controls.season_gap_report(control_table),
        "B6_differing_from_previous_run": None if previous is None else [n for n, h in hashes.items() if previous[n] != h],
        "O3_dst_days": int((table["hours_in_day"] != 24).sum()),
        "O3_missing_hour_days": int(table["O3_missing_hour"].sum()),
        "climate_modules_loaded": sorted(m for m in sys.modules if m.startswith(CLIMATE_MODULES)),
        "input_sha256": {Path(p).name: sha256_of(p) for p in required_inputs()},
        "product_sha256": hashes,
        "controls_rows": len(control_table),
    }
    atomic.write_text(json.dumps(log, indent=1) + "\n", config.OUTCOMES_LOG)
    return coverage, log


def status_of(ok):
    if ok is None:
        return "FIRST RUN"
    return "PASS" if ok else "FAIL"


def main():
    try:
        coverage, log = run()
    except caiso_fuel.Stop as stop:
        print(f"[STOP] {stop}")
        raise SystemExit(1)
    print("[B1] JJAS days with a value, and reasons for missing days")
    print(coverage.to_string(index=False))
    identity = log["B2_identity"]
    print(f"[B2a] median O5 - O5_windEIA (MW) by year: {json.dumps(log['B2a_median_O5_minus_O5_windEIA_mw'])}")
    residual = identity["max_abs_residual_mw"]
    print(f"[B2] {status_of(residual is not None and residual <= outcomes.IDENTITY_TOLERANCE_MW)} O5 = O2 + O4 + O6 on {identity['days']} days, max |residual| {residual:.3g} MW")
    print(f"[B3] share of days with |closure| < 500 MW: {json.dumps(log['B3_share_abs_closure_below_500_mw'])}")
    print(f"[B4] forecast clock: {json.dumps(log['B4_forecast_clock'])}")
    print(f"[B5] gas price gaps in June to September: {json.dumps(log['B5_gas_gaps'])}")
    differing = log["B6_differing_from_previous_run"]
    print(f"[B6] {status_of(None if differing is None else not differing)} differing products: {differing}")
    print(f"[info] O3 days with 23 or 25 hours: {log['O3_dst_days']}; days with a missing hydro hour: {log['O3_missing_hour_days']}; controls rows: {log['controls_rows']}")
    print(f"[info] climate modules loaded: {log['climate_modules_loaded']}")


if __name__ == "__main__":
    main()
