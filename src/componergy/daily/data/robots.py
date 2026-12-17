import re
from urllib.parse import quote, urlsplit

SAFE = "/*$?=&%:@!'()+,;-._~[]#"
ALWAYS_ALLOWED_PATH = "/robots.txt"


def product_token(user_agent):
    match = re.match(r"\s*([A-Za-z_-]+)", user_agent)
    return match.group(1).lower() if match else ""


def parse(text):
    groups = []
    current = None
    collecting_agents = False
    for raw_line in text.lstrip("﻿").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if ":" not in line:
            continue
        key, value = (part.strip() for part in line.split(":", 1))
        key = key.lower()
        if key == "user-agent":
            if not collecting_agents:
                current = {"agents": [], "rules": [], "crawl_delay": None}
                groups.append(current)
                collecting_agents = True
            current["agents"].append(value.lower())
        elif key in ("allow", "disallow"):
            collecting_agents = False
            if current is not None and value:
                current["rules"].append((key == "allow", value))
        elif key == "crawl-delay":
            collecting_agents = False
            if current is not None:
                try:
                    current["crawl_delay"] = float(value)
                except ValueError:
                    pass
    return groups


def select_group(groups, user_agent):
    token = product_token(user_agent)
    chosen = [g for g in groups if token and token in g["agents"]]
    name = token
    if not chosen:
        chosen = [g for g in groups if "*" in g["agents"]]
        name = "*" if chosen else None
    delays = [g["crawl_delay"] for g in chosen if g["crawl_delay"] is not None]
    return {
        "agent": name,
        "rules": [rule for g in chosen for rule in g["rules"]],
        "crawl_delay": max(delays) if delays else None,
    }


def _normalise(value):
    value = quote(value, safe=SAFE)
    return re.sub(r"%[0-9a-fA-F]{2}", lambda m: m.group(0).upper(), value)


def _matches(pattern, path):
    pattern = _normalise(pattern)
    anchored = pattern.endswith("$")
    if anchored:
        pattern = pattern[:-1]
    expression = ".*".join(re.escape(part) for part in pattern.split("*"))
    if anchored:
        expression += r"\Z"
    return re.match(expression, path) is not None


def path_of(url):
    parts = urlsplit(url)
    path = parts.path or "/"
    if parts.query:
        path += "?" + parts.query
    return _normalise(path)


def decide(text, user_agent, url):
    group = select_group(parse(text), user_agent)
    path = path_of(url)
    best = None
    if path != ALWAYS_ALLOWED_PATH:
        for allow, pattern in group["rules"]:
            if not _matches(pattern, path):
                continue
            key = (len(_normalise(pattern)), allow)
            if best is None or key > best[0]:
                best = (key, allow, pattern)
    rule = None
    allowed = True
    if best is not None:
        allowed = best[1]
        rule = f"{'Allow' if allowed else 'Disallow'}: {best[2]}"
    return {"url": url, "allowed": allowed, "rule": rule, "group": group["agent"]}


def crawl_delay(text, user_agent):
    return select_group(parse(text), user_agent)["crawl_delay"]
