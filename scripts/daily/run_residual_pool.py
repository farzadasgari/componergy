import argparse
import hashlib
import json

import numpy as np

from componergy.daily import config
from componergy.daily.data import atomic
from componergy.daily.models import residual_pool


def sha256_of(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run():
    config.ensure_dirs()
    arrays, numbers = residual_pool.build()
    residual_pool.save(arrays, config.S3A_POOL_PATH)
    log = {**numbers, "pool_sha256": sha256_of(config.S3A_POOL_PATH)}
    atomic.write_text(json.dumps(log, indent=1) + "\n", config.S3A_POOL_LOG)
    return numbers


def check_against_s3a(arrays):
    with np.load(config.S3A_POOL_PATH, allow_pickle=False) as stored:
        different = [name for name in stored.files if name not in arrays or not np.array_equal(stored[name], arrays[name], equal_nan=True)]
    if different:
        raise SystemExit(f"STOP: C0 does not reproduce the S3a pool: {different}")


def run_s3b():
    config.ensure_dirs()
    log = {}
    for candidate in config.S3B_CANDIDATES:
        arrays, dropped = residual_pool.build_s3b(candidate)
        if candidate == "C0":
            check_against_s3a(arrays)
        path = config.S3B_POOL_PATHS[candidate]
        residual_pool.save(arrays, path)
        log[candidate] = {"terms_not_identified": dropped, "pool_sha256": sha256_of(path)}
    atomic.write_text(json.dumps(log, indent=1) + "\n", config.S3B_POOL_LOG)
    return log


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--s3b", action="store_true")
    if parser.parse_args().s3b:
        log = run_s3b()
        print("[pool] C0 reproduces the S3a pool: True")
        for candidate, entry in log.items():
            print(f"[pool] {candidate}: not identified {entry['terms_not_identified']}, sha256 {entry['pool_sha256']}")
        return
    for name, value in run().items():
        print(f"[pool] {name}: {value:.4f}")


if __name__ == "__main__":
    main()
