import hashlib
import json

from componergy.daily import config
from componergy.daily.data import atomic
from componergy.daily.models import heat_only

TITLES = {
    "u1": "U1 evening forecast error",
    "u2": "U2 leave-one-summer-out RMSE of O5 by heat term",
    "u3": "U3 pooled heat contrast, p95 against median of H1, at YearC = 0",
    "u4": "U4 era drift and between-summer slope spread",
    "u5": "U5 residual noise of O5",
    "u5_lags": "U5 residual autocorrelation of O5",
    "u6": "U6 measurement check on H1 - median",
}


def sha256_of(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table_paths():
    return {
        "u1": config.HEAT_ERROR_PATH,
        "u2": config.HEAT_SHAPE_PATH,
        "u3": config.HEAT_CONTRAST_PATH,
        "u4": config.HEAT_DRIFT_PATH,
        "u5": config.HEAT_NOISE_PATH,
        "u5_lags": config.HEAT_AUTOCORR_PATH,
        "u6": config.HEAT_MEASUREMENT_PATH,
    }


def run():
    config.ensure_dirs()
    frame, reference = heat_only.load_season()
    tables, flag = heat_only.analyse(frame, reference)
    paths = table_paths()
    for name, path in paths.items():
        atomic.write_csv(tables[name], path, index=False)
    inputs = (config.OUTCOMES_DAILY_PATH, config.CONTROLS_DAILY_PATH, config.INDICES_DAILY_PATH, config.INDICES_PARAMS_PATH)
    log = {
        "heat_reference_c": reference,
        "measurement": flag,
        "input_sha256": {p.name: sha256_of(p) for p in inputs},
        "table_sha256": {p.name: sha256_of(p) for p in paths.values()},
    }
    atomic.write_text(json.dumps(log, indent=1) + "\n", config.HEAT_LOG)
    return tables, log


def main():
    tables, log = run()
    print(f"[reference] H1 June to September baseline, C: {json.dumps(log['heat_reference_c'])}")
    for name, title in TITLES.items():
        print(f"[{title}]")
        print(tables[name].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"[flag] {json.dumps(log['measurement'])}")


if __name__ == "__main__":
    main()
