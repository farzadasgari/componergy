import argparse
import sys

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


def main(argv=None):
    parser = argparse.ArgumentParser(description="Probe the CAISO fuel-mix history")
    parser.add_argument("--phase", choices=("probe",), default="probe")
    parser.parse_args(argv)
    try:
        result, requests_made = caiso_fuel.probe()
    except caiso_fuel.Stop as exc:
        print(f"[STOP] {exc}")
        sys.exit(1)
    report(result, requests_made)


if __name__ == "__main__":
    main()
