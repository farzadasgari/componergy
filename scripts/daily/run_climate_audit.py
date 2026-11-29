import argparse

from componergy.daily.data import climate_daily

STEPS = ("completeness", "staleness", "versions", "fetch202609", "revisions")


def run_fetch202609():
    raw_path = climate_daily.fetch_2026_09()
    if raw_path is None:
        return None
    ca_path = climate_daily.crop_to_ca(raw_path)
    summary = climate_daily.describe_new_month(raw_path, ca_path)
    print(f"[fetch202609] raw file size: {summary['raw_bytes']} bytes")
    print(f"[fetch202609] days: {summary['n_days']} ({summary['first_day']} to {summary['last_day']}), calendar-exact: {summary['time_exact']}")
    print(f"[fetch202609] cropped file: {ca_path} ({summary['ca_bytes']} bytes), dims of tmax: {summary['dims']}")
    print(f"[fetch202609] cropped grid equals existing CA grid: {summary['grid_equal']}")
    print(f"[fetch202609] nan fraction of tmax over CA land cells: {summary['nan_frac_tmax']:.6f}")
    return summary


RUNNERS = {
    "completeness": climate_daily.audit_completeness,
    "staleness": climate_daily.audit_staleness,
    "versions": climate_daily.fetch_version_files,
    "fetch202609": run_fetch202609,
    "revisions": climate_daily.audit_revisions,
}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Climate data audit and the 2026-09 file")
    parser.add_argument("--step", choices=[*STEPS, "all"], default="all")
    args = parser.parse_args(argv)
    selected = list(STEPS) if args.step == "all" else [args.step]
    for name in selected:
        print(f"=== {name} ===")
        RUNNERS[name]()


if __name__ == "__main__":
    main()
