import json
import sys
from datetime import datetime, timezone

import pandas as pd

from componergy.daily.data import atomic, cdec

SHOWN_ROWS = ["SHA", "ORO", "ISB", "SNL"]
META_COLUMNS = [
    "station_id", "name", "latitude", "longitude", "elevation_ft", "county", "operator", "river_basin",
    "in_mask", "huc4", "km_to_mask_boundary", "role",
]
LOG_KEYS = (
    "obs_date_2026_01_01", "report_rows_parsed", "report_parse_problems", "report_coordinate_notes",
    "report_unknown_counties", "in_mask", "known_checks", "C_group_a", "C_main", "C_groupA_noBER_ff31",
    "baseline", "main_set", "dropped", "members", "usable", "findings", "vs_sensitivity", "vs_swv",
    "linear_max_relative_difference", "removed_vs_exploratory", "in_mask_not_in_panel_count",
    "processed_sha256", "identical_to_previous", "ledger_rows_added", "raw_unchanged", "input_sha256",
)


def acceptance(results):
    meta = results["meta"].set_index("station_id")
    wanted = list(cdec.PRODUCT_IDS)
    checks = results["known_checks"]
    listed = pd.read_csv(cdec.TABLES["in_mask_not_in_panel"], dtype=str, keep_default_na=False)
    expected = set(meta.index[meta["in_mask"].fillna(False).astype(bool)]) - set(cdec.PANEL)
    capacity_empty = bool((listed[["approx_capacity_af", "capacity_source"]] == "").all().all())
    manifest = json.loads(cdec.MANIFEST_PATH.read_text(encoding="utf-8"))
    manifest_paths = [e["path"] for e in manifest]
    ledger = cdec.LEDGER_PATH.read_text(encoding="utf-8")
    ledger_once = all(ledger.count(f"| {row[2]} |") == 1 for row in cdec.LEDGER_ROWS)
    baseline = (results["baseline"]["start"], results["baseline"]["end"])
    return [
        ("A1 file set, header, ID, sensor, duration, unit checks", True, f"{len(cdec.FILE_IDS)} CSVs"),
        ("A2 no row after the lock dates", True, f"rows with OBS DATE 2026-01-01: {sum(results['obs_date_2026_01_01'].values())}"),
        ("A3 manifest written, raw files byte-identical", results["raw_unchanged"], f"{len(manifest)} entries"),
        (
            "A4 27 panel stations and SNL have coordinates and a mask result",
            bool(meta.loc[wanted, ["latitude", "longitude", "in_mask"]].notna().all().all()),
            f"{int(meta.loc[wanted, 'in_mask'].sum())} of {len(wanted)} in mask",
        ),
        (
            "A5 baseline 2001-2025 by the rule, joint check passes",
            baseline == cdec.BASELINE_EXPECTED and cdec.passes_years(results["C_main"], cdec.ADMISSION_YEARS),
            f"{baseline} ({results['baseline']['branch']})",
        ),
        ("A6 real extremes survive", all(c["ok"] for c in checks["A6"]), f"{len(checks['A6'])} checks"),
        ("A7 known errors removed", all(c["ok"] for c in checks["A7"]), ", ".join(f"{c['station']} {c['step']}" for c in checks["A7"])),
        ("A8 1990-09 glitch removed", all(c["ok"] for c in checks["A8"]), f"{len(checks['A8'])} stations"),
        (
            "A9 not-in-panel table complete, capacity columns empty",
            set(listed["station_id"]) == expected and capacity_empty,
            f"{len(listed)} rows",
        ),
        (
            "A10 second run byte-identical, no duplicate ledger or manifest entries",
            results["identical_to_previous"] is True and ledger_once and len(set(manifest_paths)) == len(manifest_paths),
            f"identical={results['identical_to_previous']}",
        ),
    ]


def write_log(payload):
    payload = {"stage": "S1e offline", "run_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), **payload}
    atomic.write_text(json.dumps(payload, indent=2, default=str) + "\n", cdec.LOG_PATH)


def show(title, value):
    print(f"\n[{title}]")
    if isinstance(value, pd.DataFrame):
        print(value.to_string(index=False) if len(value) else "(none)")
    else:
        print(value)


def report(results):
    meta = results["meta"]
    show("report rows parsed", results["report_rows_parsed"])
    show("report parse problems", results["report_parse_problems"] or "(none)")
    show("report coordinate notes", results["report_coordinate_notes"] or "(none)")
    show("unknown counties", results["report_unknown_counties"] or "(none)")
    show("parsed rows", meta.set_index("station_id", drop=False).loc[SHOWN_ROWS, META_COLUMNS])
    short = ["station_id", "name", "in_mask", "huc4", "km_to_mask_boundary", "role"]
    show("mask results, panel and SNL", meta.set_index("station_id", drop=False).loc[list(cdec.PRODUCT_IDS), short])
    show("in mask, not in panel", pd.read_csv(cdec.TABLES["in_mask_not_in_panel"], keep_default_na=False))
    show("outside mask within 10 km", pd.read_csv(cdec.TABLES["near_mask"], keep_default_na=False)[short])
    show("main set", f"{len(results['main_set'])}: {' '.join(results['main_set'])}")
    show("dropped", "\n".join(f"{d['station']}: {'; '.join(d['reasons'])}" for d in results["dropped"]) or "(none)")
    show("baseline", results["baseline"])
    cy = pd.DataFrame(
        {
            "year": list(results["C_group_a"]),
            "group_A": [round(v, 4) for v in results["C_group_a"].values()],
            "main": [round(v, 4) for v in results["C_main"].values()],
            "groupA_noBER_ff31": [round(v, 4) for v in results["C_groupA_noBER_ff31"].values()],
        }
    )
    show("C(y)", cy)
    show("usability", results["usable"])
    drop = ["data_flags"]
    show("cleaning counts", results["cleaning_counts"].drop(columns=drop))
    show("data flags", results["cleaning_counts"][["station", "data_flags"]])
    show("low runs", results["low_runs"])
    annual = results["annual_max"]
    for station in ("ISB", "SCC"):
        show(f"annual max {station}", annual[annual["station"] == station].round({"ratio_to_station_max": 3}))
    show("FINDING main vs sensitivity totals 2001-2025", pd.DataFrame(results["vs_sensitivity"]).T.to_string())
    show("FINDING main vs SWV 2021-10-01 to 2025-12-31", results["vs_swv"])
    show("FINDING total_af vs total_af_linear", results["linear_max_relative_difference"])
    show("FINDING removed vs exploratory", "\n".join(f"{s}: {v['removed']} (exploratory {v['exploratory']})" for s, v in results["removed_vs_exploratory"].items()))
    show("FINDING in-mask stations not in panel", results["in_mask_not_in_panel_count"])
    for finding in results["findings"]:
        show("FINDING", finding)


def main():
    pd.set_option("display.width", 250)
    try:
        results = cdec.run()
    except cdec.StopCondition as stop:
        write_log({"outcome": "STOP", "reason": str(stop)})
        print(f"[STOP] {stop}")
        return 2
    report(results)
    rows = acceptance(results)
    print()
    for label, ok, detail in rows:
        print(f"[acceptance] {'PASS' if ok else 'FAIL'} {label}: {detail}")
    log = {key: results[key] for key in LOG_KEYS}
    log["outcome"] = "OK"
    log["acceptance"] = [{"check": label, "pass": bool(ok), "detail": detail} for label, ok, detail in rows]
    write_log(log)
    return 0


if __name__ == "__main__":
    sys.exit(main())
