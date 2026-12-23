import hashlib
import io
import json
import sys
from pathlib import Path

import pandas as pd

from componergy.daily import config
from componergy.daily.data import atomic, caiso_fuel, controls, gasprice, outcomes

PRODUCTS = (config.OUTCOMES_DAILY_PATH, config.CONTROLS_DAILY_PATH, config.OUTCOMES_COVERAGE_PATH)
CLIMATE_MODULES = ("componergy.daily.indices.", "componergy.daily.data.climate")
CHANGED_COLUMNS = ("fcst_err_evening", "O5_supply")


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


def combined_sha256(paths):
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(f"{path.name} {sha256_of(path)}\n".encode())
    return digest.hexdigest()


def altered_columns(old_path, new_text):
    old = pd.read_csv(old_path, dtype=str, keep_default_na=False)
    new = pd.read_csv(io.StringIO(new_text), dtype=str, keep_default_na=False)
    names = [name for name in dict.fromkeys([*old.columns, *new.columns]) if name not in CHANGED_COLUMNS]
    return [name for name in names if name not in old.columns or name not in new.columns or not old[name].equals(new[name])]


def require_unchanged(table_text, control_text):
    if config.OUTCOMES_DAILY_PATH.exists():
        altered = altered_columns(config.OUTCOMES_DAILY_PATH, table_text)
        if altered:
            raise caiso_fuel.Stop(f"columns of {config.OUTCOMES_DAILY_PATH.name} would change: {altered}")
    if config.CONTROLS_DAILY_PATH.exists() and config.CONTROLS_DAILY_PATH.read_bytes() != control_text.encode():
        raise caiso_fuel.Stop(f"{config.CONTROLS_DAILY_PATH.name} would change")


def run():
    config.ensure_dirs()
    for path in required_inputs():
        if not Path(path).exists():
            raise FileNotFoundError(str(path))
    previous = {p.name: sha256_of(p) for p in PRODUCTS} if all(p.exists() for p in PRODUCTS) else None
    sources, detail = outcomes.load_sources()
    days = outcomes.jjas_days()
    table, reasons = outcomes.build_outcomes(days=days, **sources)
    coverage = outcomes.coverage_table(table, reasons)
    control_table = controls.build_controls(controls.read_prices(gasprice.OUT_PATH))

    stored = table.copy()
    stored.insert(0, "date", days.strftime("%Y-%m-%d"))
    require_unchanged(stored.to_csv(index=False), control_table.to_csv(index=False))
    atomic.write_csv(stored, config.OUTCOMES_DAILY_PATH, index=False)
    if not config.CONTROLS_DAILY_PATH.exists():
        atomic.write_csv(control_table, config.CONTROLS_DAILY_PATH, index=False)
    atomic.write_csv(coverage, config.OUTCOMES_COVERAGE_PATH, index=False)

    hashes = {p.name: sha256_of(p) for p in PRODUCTS}
    log = {
        "identity_O5": outcomes.identity_check(table),
        "identity_O5_supply": outcomes.supply_identity_check(table),
        "clock_hourly_changes": detail["clock"],
        "max_abs_demand_parsing_gap_mw": detail["max_abs_demand_parsing_gap_mw"],
        "gas_gaps": controls.season_gap_report(control_table),
        "other_columns_unchanged": True,
        "O3_dst_days": int((table["hours_in_day"] != 24).sum()),
        "O3_missing_hour_days": int(table["O3_missing_hour"].sum()),
        "climate_modules_loaded": sorted(m for m in sys.modules if m.startswith(CLIMATE_MODULES)),
        "input_sha256": {Path(p).name: sha256_of(p) for p in required_inputs()},
        "caiso_demand_files": {"count": len(detail["files"]), "combined_sha256": combined_sha256(detail["files"])},
        "product_sha256": hashes,
        "controls_rows": len(control_table),
    }
    atomic.write_text(json.dumps(log, indent=1) + "\n", config.OUTCOMES_LOG)
    differing = None if previous is None else [n for n, h in hashes.items() if previous[n] != h]
    return coverage, log, differing


def status_of(ok):
    return "PASS" if ok else "FAIL"


def within(value):
    return value is not None and value <= outcomes.IDENTITY_TOLERANCE_MW


def main():
    try:
        coverage, log, differing = run()
    except caiso_fuel.Stop as stop:
        print(f"[STOP] {stop}")
        raise SystemExit(1)
    print("[coverage] JJAS days with a value, and reasons for missing days")
    print(coverage.to_string(index=False))
    print("[P2] correlation of hourly changes, CAISO current demand against day-ahead forecast")
    for year, row in log["clock_hourly_changes"].items():
        values = " ".join(f"{k:+d}: {v:.4f}" for k, v in row["r"].items())
        print(f"  {year}  hours {row['hours']}  {values}  best {row['best_shift']:+d}")
    identity = log["identity_O5"]
    print(f"[identity] {status_of(within(identity['max_abs_residual_mw']))} O5 = O2 + O4 + O6 on {identity['days']} days, max |residual| {identity['max_abs_residual_mw']:.3g} MW")
    supply = log["identity_O5_supply"]
    closure = supply["max_abs_residual_closure_mw"]
    ok = within(supply["max_abs_residual_parts_mw"]) and closure is not None and closure <= outcomes.STORED_ROUNDING_TOLERANCE_MW
    print(f"[P3] {status_of(ok)} O5_supply = O2_reported + O4 + O6 ({supply['days_parts']} days, {supply['max_abs_residual_parts_mw']:.3g} MW) = O5 - closure ({supply['days_closure']} days, {supply['max_abs_residual_closure_mw']:.3g} MW)")
    print("[A2] PASS every other column unchanged")
    print(f"[info] max |demand parsing gap| {log['max_abs_demand_parsing_gap_mw']:.3g} MW; differing products from the previous run: {differing}")
    print(f"[info] climate modules loaded: {log['climate_modules_loaded']}")


if __name__ == "__main__":
    main()
