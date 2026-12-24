import argparse
import hashlib
import json
import resource
import time

from componergy.daily import config
from componergy.daily.data import atomic
from componergy.daily.models import simulate

FORMAT = "%.6f"


def table_paths(tag):
    paths = {
        "results": config.S3A_RESULTS_PATH,
        "qualification": config.S3A_QUALIFICATION_PATH,
        "mde": config.S3A_MDE_PATH,
        "x1": config.S3A_X1_PATH,
    }
    if not tag:
        return paths, config.S3A_LOG
    paths = {name: path.with_name(path.name.replace("s3a_", f"s3a_{tag}_")) for name, path in paths.items()}
    return paths, config.S3A_LOG.with_name(f"s3a_{tag}_simulation.json")


def sha256_of(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(replicates=simulate.REPLICATES, tag="", progress=lambda message: None):
    config.ensure_dirs()
    tables, info = simulate.run(replicates, progress)
    paths, log_path = table_paths(tag)
    for name, path in paths.items():
        atomic.write_csv(tables[name], path, index=False, float_format=FORMAT)
    info["replicates"] = replicates
    info["input_sha256"] = {p.name: sha256_of(p) for p in (config.S3A_POOL_PATH, config.INDICES_DAILY_PATH, config.CONTROLS_DAILY_PATH)}
    info["table_sha256"] = {p.name: sha256_of(p) for p in paths.values()}
    atomic.write_text(json.dumps(info, indent=1) + "\n", log_path)
    return tables, info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--replicates", type=int, default=simulate.REPLICATES)
    parser.add_argument("--tag", default="")
    options = parser.parse_args()
    started = time.monotonic()

    def progress(message):
        print(f"[{time.monotonic() - started:7.1f} s] {message}", flush=True)

    tables, info = run(options.replicates, options.tag, progress)
    print(f"[constants] {json.dumps(info['constants'])}")
    print(f"[k] {info['k']:.4f}")
    print(f"[I-4 first stage] kept: {info['first_stage_kept']}, absorbed: {info['first_stage_absorbed']}")
    print(tables["qualification"].to_string(index=False, float_format="{:.3f}".format))
    print(f"[sha256] {json.dumps(info['table_sha256'])}")
    print(f"[peak memory] {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.2f} GB")


if __name__ == "__main__":
    main()
