import hashlib
import json
import time
from urllib.parse import urlsplit

import requests

from componergy.daily import config
from componergy.daily.data import atomic, fetch, robots

LOG_PATH = config.OUT_LOGS / "cl1_robots_audit.json"
DELAY_SECONDS = 2.0
TIMEOUT = 60


def urls_by_host(entries):
    hosts = {}
    for entry in entries:
        parts = urlsplit(entry["url"])
        hosts.setdefault(f"{parts.scheme}://{parts.netloc}", []).append(entry["url"])
    return hosts


def audit_host(origin, urls, agent):
    record = {"robots_url": f"{origin}/robots.txt", "status": None, "sha256": None, "error": None}
    text = None
    try:
        response = requests.get(record["robots_url"], headers={"User-Agent": agent}, timeout=TIMEOUT, allow_redirects=False)
    except requests.RequestException as exc:
        record["error"] = type(exc).__name__
    else:
        record["status"] = response.status_code
        body = response.content
        content_type = response.headers.get("Content-Type", "")
        response.close()
        if response.status_code == 404:
            text = ""
        elif response.status_code == 200:
            record["sha256"] = hashlib.sha256(body).hexdigest()
            decoded = body.decode("utf-8", errors="replace")
            if "html" in content_type.lower() or decoded.lstrip().startswith("<"):
                record["error"] = "HTML page, not a robots file"
            else:
                text = decoded
        elif "Location" in response.headers:
            record["error"] = f"redirect to {response.headers['Location']}"
    if text is None:
        record["decisions"] = [{"url": url, "allowed": None, "rule": None, "group": None} for url in urls]
    else:
        record["decisions"] = [robots.decide(text, agent, url) for url in urls]
    return record


def summarise(origin, record):
    decisions = record["decisions"]
    return {
        "host": urlsplit(origin).netloc,
        "status": record["status"],
        "urls": len(decisions),
        "allowed": sum(d["allowed"] is True for d in decisions),
        "disallowed": sum(d["allowed"] is False for d in decisions),
        "undetermined": sum(d["allowed"] is None for d in decisions),
    }


def main():
    agent = fetch.request_user_agent()
    with open(config.DOWNLOAD_MANIFEST_PATH, encoding="utf-8") as handle:
        hosts = urls_by_host(json.load(handle))
    records = {}
    for index, (origin, urls) in enumerate(hosts.items()):
        if index:
            time.sleep(DELAY_SECONDS)
        records[origin] = audit_host(origin, urls, agent)
    summary = [summarise(origin, record) for origin, record in records.items()]
    payload = {"n_requests": len(records), "summary": summary, "hosts": records}
    atomic.write_text(json.dumps(payload, indent=2) + "\n", LOG_PATH)
    print(f"{'host':28} {'status':>6} {'urls':>5} {'allowed':>7} {'disallowed':>10} {'undetermined':>12}")
    for row in summary:
        print(f"{row['host']:28} {str(row['status']):>6} {row['urls']:>5} {row['allowed']:>7} {row['disallowed']:>10} {row['undetermined']:>12}")
    print(f"[audit] requests: {len(records)}; hosts: {len(hosts)}")


if __name__ == "__main__":
    main()
