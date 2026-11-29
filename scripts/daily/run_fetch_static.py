import argparse

from componergy.daily import config
from componergy.daily.data import eia860, gasprice, population, wbd, wsihist

SOURCES = {
    "population": population.run,
    "wbd": wbd.run,
    "wsihist": wsihist.run,
    "eia860": eia860.run,
    "gasprice": gasprice.run,
}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Fetch and build the static daily data sources")
    parser.add_argument("--only", choices=[*SOURCES, "all"], default="all")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    config.ensure_dirs()
    selected = list(SOURCES) if args.only == "all" else [args.only]
    for name in selected:
        print(f"=== {name} ===")
        SOURCES[name](force=args.force)


if __name__ == "__main__":
    main()
