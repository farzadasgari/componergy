import datetime
import hashlib
import json
import logging
import os
import threading
import time
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import requests

from componergy.daily import config
from componergy.daily.data import robots

USER_AGENT = "componergy-daily"
CHUNK_BYTES = 1024 * 1024
USER_AGENT_ENV = "COMPONERGY_USER_AGENT"
MAX_REDIRECTS = 5
REDIRECTS = (301, 302, 303, 307, 308)

LOGGER = logging.getLogger(__name__)

_MANIFEST_LOCK = threading.Lock()
_ROBOTS_LOCK = threading.Lock()
_ROBOTS_CACHE = {}


class DatasetNotAvailableError(Exception):
    pass


class RobotsError(Exception):
    pass


def request_user_agent():
    value = os.environ.get(USER_AGENT_ENV, "").strip()
    if not value:
        raise RobotsError(f"{USER_AGENT_ENV} is not set; no request made")
    return value


def _load_robots(origin, agent, timeout):
    url = f"{origin}/robots.txt"
    try:
        response = requests.get(url, headers={"User-Agent": agent}, timeout=timeout)
    except requests.RequestException as exc:
        raise RobotsError(f"{url}: request failed: {type(exc).__name__}")
    try:
        status = response.status_code
        if status == 404:
            return ""
        if status != 200:
            raise RobotsError(f"{url}: HTTP {status}")
        text = response.content.decode("utf-8", errors="replace")
        if "html" in response.headers.get("Content-Type", "").lower() or text.lstrip().startswith("<"):
            raise RobotsError(f"{url}: returned an HTML page, not a robots file")
        return text
    finally:
        response.close()


def check_allowed(url, timeout=120):
    agent = request_user_agent()
    parts = urlsplit(url)
    origin = f"{parts.scheme}://{parts.netloc}"
    with _ROBOTS_LOCK:
        if origin not in _ROBOTS_CACHE:
            _ROBOTS_CACHE[origin] = _load_robots(origin, agent, timeout)
        text = _ROBOTS_CACHE[origin]
    decision = robots.decide(text, agent, url)
    LOGGER.info("robots %s %s rule=%s", "allowed" if decision["allowed"] else "disallowed", url, decision["rule"])
    if not decision["allowed"]:
        raise RobotsError(f"robots.txt disallows {url}: {decision['rule']}")
    return agent


def _open(url, params, timeout):
    target = _final_url(url, params)
    for hop in range(MAX_REDIRECTS + 1):
        agent = check_allowed(target, timeout)
        response = requests.get(
            url if hop == 0 else target,
            params=params if hop == 0 else None,
            headers={"User-Agent": agent},
            stream=True,
            timeout=timeout,
            allow_redirects=False,
        )
        location = response.headers.get("Location")
        if response.status_code not in REDIRECTS or not location:
            return response
        response.close()
        target = urljoin(target, location)
    raise requests.HTTPError(f"too many redirects for {url}")


def _repo_relative(path):
    path = Path(path).resolve()
    try:
        return path.relative_to(config.REPO_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def _sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _final_url(url, params):
    return requests.Request("GET", url, params=params).prepare().url


def _now_utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def _stream_once(url, params, tmp_path, timeout):
    response = _open(url, params, timeout)
    try:
        status = response.status_code
        if status == 404:
            raise DatasetNotAvailableError(f"404 Not Found: {url}")
        if status == 429 or status >= 500:
            return None, status
        if status >= 300:
            raise requests.HTTPError(f"HTTP {status} for {url}")
        digest = hashlib.sha256()
        size = 0
        with open(tmp_path, "wb") as handle:
            for chunk in response.iter_content(chunk_size=CHUNK_BYTES):
                if not chunk:
                    continue
                handle.write(chunk)
                digest.update(chunk)
                size += len(chunk)
        headers = response.headers
        return {
            "bytes": size,
            "sha256": digest.hexdigest(),
            "etag": headers.get("ETag"),
            "last_modified": headers.get("Last-Modified"),
        }, status
    finally:
        response.close()


def fetch_file(
    url, destination, *, params=None, retries=5, backoff=2.0, timeout=120, force=False
):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    full_url = _final_url(url, params)
    if destination.exists() and not force:
        modified = datetime.datetime.fromtimestamp(
            destination.stat().st_mtime, datetime.timezone.utc
        )
        return {
            "name": destination.name,
            "url": full_url,
            "destination": _repo_relative(destination),
            "bytes": destination.stat().st_size,
            "sha256": _sha256_of(destination),
            "downloaded_at": modified.isoformat(timespec="seconds"),
            "etag": None,
            "last_modified": None,
            "skipped": True,
        }
    tmp_path = destination.with_name(destination.name + ".tmp")
    last_error = None
    for attempt in range(retries + 1):
        if attempt:
            time.sleep(backoff ** (attempt - 1))
        try:
            result, status = _stream_once(url, params, tmp_path, timeout)
        except (
            requests.ConnectionError,
            requests.Timeout,
            requests.exceptions.ChunkedEncodingError,
        ) as exc:
            last_error = exc
            continue
        if result is None:
            last_error = requests.HTTPError(f"HTTP {status} for {url}")
            continue
        os.replace(tmp_path, destination)
        return {
            "name": destination.name,
            "url": full_url,
            "destination": _repo_relative(destination),
            "bytes": result["bytes"],
            "sha256": result["sha256"],
            "downloaded_at": _now_utc(),
            "etag": result["etag"],
            "last_modified": result["last_modified"],
            "skipped": False,
        }
    if tmp_path.exists():
        tmp_path.unlink()
    raise last_error


def _read_manifest(path):
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def record(entry):
    path = Path(config.DOWNLOAD_MANIFEST_PATH)
    entry = {k: v for k, v in entry.items() if k != "skipped"}
    with _MANIFEST_LOCK:
        entries = _read_manifest(path)
        for index, existing in enumerate(entries):
            if existing.get("destination") == entry["destination"]:
                if existing.get("sha256") != entry["sha256"]:
                    entries[index] = entry
                else:
                    return existing
                break
        else:
            entries.append(entry)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_name(path.name + ".tmp")
        with open(tmp_path, "w", encoding="utf-8") as handle:
            json.dump(entries, handle, indent=2)
            handle.write("\n")
        os.replace(tmp_path, path)
    return entry


def fetch_and_record(url, destination, **kwargs):
    entry = fetch_file(url, destination, **kwargs)
    record(entry)
    return entry
