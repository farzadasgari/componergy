from componergy.daily import config
from componergy.daily.data import atomic
from componergy.daily.models import main_results
from scripts.daily import run_summer_2026


def run():
    config.ensure_dirs()
    frame, hours, levels = run_summer_2026.combined_frame()
    main_results.checks(frame, hours)
    table, summers = main_results.need_robustness(frame, hours, levels)
    atomic.write_csv(table, config.F1_ROBUSTNESS_PATH, index=False, float_format="%.6f")
    atomic.write_csv(summers, config.F1_ROBUSTNESS_SUMMERS_PATH, index=False, float_format="%.6f")
    return table, summers


def main():
    table, summers = run()
    print(table.to_string(index=False, float_format="{:.3f}".format))
    separate = summers[summers["variant"].str.startswith("separate")]
    print(separate.pivot(index=["year", "days", "hot_days"], columns="outcome", values="contrast").to_string(float_format="{:.0f}".format))


if __name__ == "__main__":
    main()
