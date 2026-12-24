import hashlib
import json

from componergy.daily import config
from componergy.daily.data import atomic
from componergy.daily.models import residual_pool


def run():
    config.ensure_dirs()
    arrays, numbers = residual_pool.build()
    residual_pool.save(arrays, config.S3A_POOL_PATH)
    log = {**numbers, "pool_sha256": hashlib.sha256(config.S3A_POOL_PATH.read_bytes()).hexdigest()}
    atomic.write_text(json.dumps(log, indent=1) + "\n", config.S3A_POOL_LOG)
    return numbers


def main():
    for name, value in run().items():
        print(f"[pool] {name}: {value:.4f}")


if __name__ == "__main__":
    main()
