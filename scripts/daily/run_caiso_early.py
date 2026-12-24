import hashlib
import json
import sys

from componergy.daily import config
from componergy.daily.data import atomic, caiso_early, caiso_fuel

TABLES = ("K1", "K2", "K3", "K4", "summers", "archive_counts", "github_bad")


def sha256_of(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def run():
    config.ensure_dirs()
    outcomes_before = sha256_of(config.OUTCOMES_DAILY_PATH)
    previous = sha256_of(config.OUTCOMES_EARLY_PATH)
    result = caiso_early.build()
    atomic.write_csv(result["outcomes"], config.OUTCOMES_EARLY_PATH, index=False, float_format="%.3f")
    if sha256_of(config.OUTCOMES_DAILY_PATH) != outcomes_before:
        raise caiso_fuel.Stop(f"{config.OUTCOMES_DAILY_PATH.name} changed during the build")
    log = {name: json.loads(result[name].to_json(orient="records")) for name in TABLES}
    log.update({name: result[name] for name in ("hour_shift", "K5", "K6", "gates", "github_counts")})
    log["outcomes_daily_sha256"] = outcomes_before
    log["outcomes_early_sha256"] = sha256_of(config.OUTCOMES_EARLY_PATH)
    atomic.write_text(json.dumps(log, indent=1) + "\n", config.S1J_CHECKS_LOG)
    return result, log, None if previous is None else previous == log["outcomes_early_sha256"]


def main():
    try:
        result, log, identical = run()
    except caiso_fuel.Stop as stop:
        print(f"[STOP] {stop}")
        return 1
    for name in ("archive_counts", "github_bad"):
        print(f"\n[B1] {name}")
        print(result[name].to_string(index=False))
    print(f"[B1] GitHub table: {log['github_counts']}")
    print(f"\n[K1] valid evenings per summer\n{result['K1'].to_string(index=False)}")
    print(f"\n[K2] correlation of hourly changes, GitHub against CAISO supply side\n{result['K2'].to_string(index=False)}")
    print(f"[K2] hours added to the label-1 clock: {log['hour_shift']:+d}")
    print(f"\n[K3] archive against GitHub\n{result['K3'].to_string(index=False, float_format='{:.4f}'.format)}")
    print(f"\n[K4] evening R_early (GitHub) minus O5_supply\n{result['K4'].to_string(index=False, float_format='{:.1f}'.format)}")
    print(f"\n[K5] {log['K5']}")
    print(f"[K6] {log['K6']}")
    print(f"\n[J5] summers\n{result['summers'].to_string(index=False)}")
    for name, passed in log["gates"].items():
        print(f"[{name}] {'PASS' if passed else 'FAIL'}")
    print(f"\n[output] {config.OUTCOMES_EARLY_PATH.name}: {len(result['outcomes'])} rows; identical to previous build: {identical}")
    print(f"[output] outcomes_daily.csv unchanged: {log['outcomes_daily_sha256']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
