import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from componergy.daily import config

PATH_NAMES = [
    "DATA_DAILY",
    "DATA_RAW",
    "DATA_INTERMEDIATE",
    "DATA_PROCESSED",
    "OUTPUTS_DAILY",
    "OUT_TABLES",
    "OUT_FIGURES",
    "OUT_LOGS",
    "DOCS_DAILY",
    "PREREG_PATH",
]


def test_repo_root_has_pyproject():
    assert (config.REPO_ROOT / "pyproject.toml").exists()


def test_paths_under_repo():
    for name in PATH_NAMES:
        getattr(config, name).relative_to(config.REPO_ROOT)


def test_season_months():
    assert config.SEASON_MONTHS == (6, 7, 8, 9)


def test_baseline_excludes_holdout():
    assert config.BASELINE_END_YEAR < config.HOLDOUT_YEAR


def test_seeds():
    assert config.SEED_RESAMPLING == 42
    assert config.SEED_COPULA == 0


def test_season_mask():
    idx = pd.date_range("2024-05-30", "2024-10-02")
    mask = config.season_mask(idx)
    expected = (idx >= "2024-06-01") & (idx <= "2024-09-30")
    assert mask.dtype == bool
    assert np.array_equal(mask, expected)


def test_ensure_dirs_idempotent(tmp_path, monkeypatch):
    dirs = {
        "DATA_RAW": tmp_path / "data" / "daily" / "raw",
        "DATA_INTERMEDIATE": tmp_path / "data" / "daily" / "intermediate",
        "DATA_PROCESSED": tmp_path / "data" / "daily" / "processed",
        "OUT_TABLES": tmp_path / "outputs" / "daily" / "tables",
        "OUT_FIGURES": tmp_path / "outputs" / "daily" / "figures",
        "OUT_LOGS": tmp_path / "outputs" / "daily" / "logs",
        "DOCS_DAILY": tmp_path / "docs" / "daily",
    }
    for name, path in dirs.items():
        monkeypatch.setattr(config, name, path)
    config.ensure_dirs()
    config.ensure_dirs()
    for path in dirs.values():
        assert Path(path).is_dir()


def test_holidays_california():
    import holidays

    ca = holidays.US(state="CA", years=2025)
    assert datetime.date(2025, 7, 4) in ca
    assert datetime.date(2025, 12, 25) in ca
