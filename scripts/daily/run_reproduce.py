import time

from componergy.daily import config, release_inputs
from scripts.daily import run_main_results, run_need_robustness, run_paper_figures, run_paper_numbers, run_summer_2026, run_supplement_figures

STEPS = (
    ("main results, summers 2018 to 2025", run_main_results.run),
    ("main results with summer 2026", run_summer_2026.run_results),
    ("paper numbers and figure tables", run_paper_numbers.run),
    ("robustness of need and imports", run_need_robustness.run),
    ("source data, main figures and Supplementary Figs 1 and 2", lambda: run_paper_figures.main(["--source-data"])),
    ("Supplementary Figs 3 to 12", lambda: run_supplement_figures.main([])),
)


def main():
    missing = release_inputs.missing_inputs()
    if missing:
        names = "\n".join(f"  {path.relative_to(config.REPO_ROOT)}" for path in missing)
        raise SystemExit(f"unpack the data package in the repository folder first; these files are missing:\n{names}")
    started = time.monotonic()
    for number, (label, step) in enumerate(STEPS, start=1):
        print(f"[{number}/{len(STEPS)}] {label}", flush=True)
        step()
        print(f"[{number}/{len(STEPS)}] done after {time.monotonic() - started:.0f} s", flush=True)


if __name__ == "__main__":
    main()
