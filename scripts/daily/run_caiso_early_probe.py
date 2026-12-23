import json
import sys

from componergy.daily.data import caiso_early_probe, caiso_fuel


def report(result, requests_made):
    for host, item in result["robots"].items():
        print(f"[robots] {host}: HTTP {item['status']}; crawl-delay: {item['crawl_delay']}")
        for decision in item["decisions"]:
            print(f"[robots]   {'allowed' if decision['allowed'] else 'DISALLOWED'} {decision['url']} ({decision['rule']})")
    for name, route in result["routes"].items():
        print(f"\n[{name}] {route['status']}" + (f": {route['reason']}" if route.get("reason") else ""))
        for item in route["results"]:
            detail = item.get("error") or f"HTTP {item['status']}; file: {item.get('file')}"
            print(f"  {item.get('date', '')} {item.get('kind', '')} {item['url']} -> {detail}")
            if "structure" in item:
                for section in item["structure"]["sections"]:
                    print(f"    section: {json.dumps(section)}")
                print(f"    categories: {item['structure']['categories_present']}")
        for key, value in route.items():
            if key not in ("status", "reason", "results"):
                print(f"  {key}: {json.dumps(value)}")
    print(f"\n[requests] this run: {requests_made}; all runs: {len(result['requests'])}")
    print(f"[{result['status']}]")


def main():
    try:
        result, made = caiso_early_probe.probe()
    except caiso_fuel.Stop as exc:
        print(f"[stop] {exc}", file=sys.stderr)
        return 1
    report(result, made)
    return 0


if __name__ == "__main__":
    sys.exit(main())
