import argparse
import os
import sys

from componergy.daily.data import eia930

PRINT_ORDER = (
    "eia930_coverage_by_halfyear.csv",
    "eia930_column_coverage.csv",
    "eia930_flag_columns.csv",
    "eia930_closure_by_halfyear.csv",
    "eia930_forecast.csv",
    "eia930_dst_rowcounts.csv",
    "eia930_break_screen.csv",
    "eia930_closure_window.csv",
)


def report(log, tables, robots_record):
    decisions = robots_record.get("decisions", [])
    rules = sorted({str(d["rule"]) for d in decisions})
    print(f"[robots] HTTP {robots_record.get('status')}; all allowed: {all(d['allowed'] for d in decisions)}; matched rules: {rules}; crawl-delay: {robots_record.get('crawl_delay')}")
    if robots_record.get("status") == 404:
        print("[robots] no robots.txt (404): no restrictions under RFC 9309")
    print(f"[requests] this run: {log['requests_this_run']}; all runs: {len(log['requests'])}")
    print(f"[schema] identical headers: {log['identical_headers']}; see eia930_schema.csv and eia930_schema_by_file.csv")
    for role, item in log["roles"].items():
        print(f"[role] {role}: names={item['names']} unresolved_files={item['unresolved_files']} candidates={item['candidates']}")
    print(f"[fuel evidence] {log['fuel_evidence_columns']}")
    print(f"[guard] largest local date: {log['largest_local_date']}")
    print(f"[codes] {log['ba_codes']}")
    for name, count in log["ciso_rows_per_file"].items():
        print(f"[subset] {name}: {count}")
    print(f"[closure] smaller-median sign: { {k: v['smaller_median_identity'] for k, v in log['closure_sign'].items()} }")
    for family, files in log["closure_unresolved"].items():
        print(f"[closure] {family} unresolved in {len(files)} files: {sorted(set(files.values()))}")
    for table in PRINT_ORDER:
        if table in tables:
            print(f"\n== {table} ==")
            print(tables[table].to_string(index=False))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Download and audit EIA-930 BALANCE files")
    parser.add_argument("--phase", choices=("explore", "confirm"), default="explore")
    parser.add_argument("--user-agent", default=os.environ.get(eia930.USER_AGENT_ENV))
    args = parser.parse_args(argv)
    try:
        log, tables, robots_record = eia930.run(args.user_agent, phase=args.phase)
    except eia930.Stop as exc:
        print(f"[STOP] {exc}")
        sys.exit(1)
    report(log, tables, robots_record)


if __name__ == "__main__":
    main()
