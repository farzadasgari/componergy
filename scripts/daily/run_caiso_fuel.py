import argparse
import sys

import pandas as pd

from componergy.daily.data import caiso_fuel


def report(result, requests_made):
    for host, item in result["robots"].items():
        print(f"[robots] {host}: HTTP {item['status']}; crawl-delay: {item['crawl_delay']}; sha256: {item['sha256']}")
        for decision in item["decisions"]:
            print(f"[robots]   {'allowed' if decision['allowed'] else 'DISALLOWED'} {decision['url']} ({decision['rule']})")
    print(f"[requests] this run: {requests_made}; all runs: {len(result['requests'])}")
    for source, route in result["routes"].items():
        print(f"\n[route] {source}")
        for key, value in route.items():
            print(f"   {key}: {value}")
    print("\n[probe]")
    for key, value in result["probe"].items():
        print(f"   {key}: {value}")
    print(f"\n[{result['status']}]")


def show(log, key):
    print(f"[{key}]")
    print(pd.DataFrame(log[key]).to_string(index=False))


def report_checks(log):
    print(f"[g1] {log['g1']}")
    for key, value in log["g2"].items():
        if key in ("header_variants", "dst_days"):
            print(f"[g2] {key}:")
            print(pd.DataFrame(value).to_string(index=False))
        elif key == "days_not_288_full_rows":
            print(f"[g2] {key}: {len(value)} days")
        else:
            print(f"[g2] {key}: {value}")
    show(log, "alignment_periods")
    print(f"[alignment] hours dropped at changes: {log['alignment_hours_dropped_at_changes']}")
    show(log, "alignment_residual")
    for key in ("g3_shift", "g4_hydro", "g7_imports"):
        show(log, key)
    for key in ("g5_fill", "g7_blank_2024h2"):
        print(f"[{key}] {log[key]}")
    for key in ("g8_profile", "g8_correlation", "g9_closure", "c_closure", "c_closure_by_hour", "c_other_share"):
        show(log, key)
    print(f"[c_other_share_screen] {log['c_other_share_screen']}")
    for notice in log["notices"]:
        print(f"[notice] {notice}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Probe the CAISO fuel-mix history")
    parser.add_argument("--phase", choices=("probe", "probe-demand", "download", "check", "b", "d"), default="probe")
    args = parser.parse_args(argv)
    try:
        if args.phase == "probe-demand":
            described, made = caiso_fuel.probe_demand()
            for key, value in described.items():
                print(f"   {key}: {value}")
            print(f"[requests] this run: {made}")
        if args.phase in ("download", "b"):
            made = 0
            for kind in ("fuelsource", "demand"):
                made += caiso_fuel.download(kind=kind, progress=lambda line: print(line, flush=True))
            print(f"[requests] this run: {made}")
        if args.phase in ("check", "b"):
            report_checks(caiso_fuel.check())
        if args.phase == "d":
            for title, table in caiso_fuel.phase_d_sections(caiso_fuel.phase_d()):
                print(f"[{title}]")
                print(table.to_string(index=False))
        if args.phase != "probe":
            return
        result, requests_made = caiso_fuel.probe()
    except caiso_fuel.Stop as exc:
        print(f"[STOP] {exc}")
        sys.exit(1)
    report(result, requests_made)


if __name__ == "__main__":
    main()
