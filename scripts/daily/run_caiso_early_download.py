import sys

from componergy.daily import config
from componergy.daily.data import caiso_early, caiso_fuel, eia930


def say(message):
    print(message, flush=True)


def main():
    config.ensure_dirs()
    try:
        coverage = caiso_early.download(progress=say)
    except caiso_fuel.Stop as stop:
        say(f"[STOP] {stop}")
        return 1
    log = eia930.read_json(config.S1J_DOWNLOAD_LOG)
    say(coverage.to_string(index=False))
    for day, reason in sorted(log.get("missing", {}).items()):
        say(f"[missing] {day}: {reason}")
    say(f"[requests] all runs: {len(log.get('requests', []))}")
    say("[done]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
