import json
import time

from componergy.daily import config
from componergy.daily.data import atomic
from componergy.daily.models import paper_numbers
from scripts.daily import run_main_results, run_summer_2026

LONG_TABLES = ("n8_hours", "n9_fleet", "f1_day_means", "f2_lines", "f4_need_surface", "f4_grids")
INPUTS = (config.OUTCOMES_DAILY_PATH, config.V26_OUTCOMES_PATH, config.OUTCOMES_EARLY_PATH, config.CONTROLS_DAILY_PATH, config.INDICES_DAILY_PATH, config.CAISO_HOURLY_PATH, config.CAISO_R_PATH, config.CAISO_DEMAND_PATH, config.V26_HOURLY_PATH)


def run(progress=lambda message: None):
    config.ensure_dirs()
    frame, _, levels = run_summer_2026.combined_frame()
    tables, info = paper_numbers.run(frame, levels, progress=progress)
    if set(tables) != set(config.P1_TABLE_NAMES):
        raise ValueError("the tables differ from the configured names")
    for name, path in config.P1_TABLE_PATHS.items():
        atomic.write_csv(tables[name], path, index=False, float_format="%.6f")
    info["input_sha256"] = {path.name: run_main_results.sha256_of(path) for path in INPUTS}
    info["table_sha256"] = {path.name: run_main_results.sha256_of(path) for path in config.P1_TABLE_PATHS.values()}
    atomic.write_text(json.dumps(info, indent=1) + "\n", config.P1_LOG)
    return tables, info


def main():
    started = time.monotonic()
    tables, info = run(lambda message: print(f"[{time.monotonic() - started:6.1f} s] {message}", flush=True))
    for name, table in tables.items():
        print(f"[{name}] {len(table)} rows")
        if name not in LONG_TABLES:
            print(table.to_string(index=False, float_format="{:.3f}".format))
    print(f"[info] {json.dumps({k: v for k, v in info.items() if not k.endswith('sha256')})}")


if __name__ == "__main__":
    main()
