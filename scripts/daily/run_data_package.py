import hashlib
import io
import json
import zipfile

import pandas as pd

from componergy.daily import config, release_inputs, release_notes
from scripts.daily import run_paper_figures, run_summer_2026

README_NAME, CHECKSUM_NAME = "DATA_README.md", "checksums_sha256.txt"
RESERVOIR_COLUMNS = ["D5", "D5_lag2"]
STAMP = (2026, 12, 28, 0, 0, 0)
GAS_PRICE_DAYS = ("2009-12-01", "2026-09-30")
ORIGINALS = (config.P1_STATE_PATH, config.P1_REGIONS_PATH, config.V26_GATE_LOG, config.OUTCOMES_LOG)


def content_of(path):
    if path not in (config.INDICES_DAILY_PATH, config.GAS_PRICE_PATH):
        return path.read_bytes()
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    if path == config.GAS_PRICE_PATH:
        table = table[table["date"].between(*GAS_PRICE_DAYS)]
    return table.drop(columns=RESERVOIR_COLUMNS, errors="ignore").to_csv(index=False, lineterminator="\n").encode("utf-8")


def packaged_files():
    names = release_notes.described()
    expected = {path.relative_to(config.REPO_ROOT).as_posix() for path in release_inputs.INPUTS}
    if not expected <= set(names):
        raise ValueError(f"no description for {sorted(expected - set(names))}")
    found = {path.relative_to(config.REPO_ROOT).as_posix() for path in config.F1_SOURCE_DIR.iterdir() if path.is_file()}
    listed = {name for name in names if name.startswith(config.F1_SOURCE_DIR.relative_to(config.REPO_ROOT).as_posix())}
    if found != listed:
        raise ValueError(f"the source data and their list differ: {sorted(found ^ listed)}")
    return {name: content_of(config.REPO_ROOT / name) for name in names}


def rows_of(name, content):
    if name.endswith(".csv"):
        return f"{len(pd.read_csv(io.BytesIO(content), dtype=str)):,}"
    if name.endswith(".geojson"):
        return str(len(json.loads(content)["features"]))
    return "–"


def columns_of(files):
    seen = {}
    for name, content in files.items():
        if name.endswith(".csv"):
            for column in pd.read_csv(io.BytesIO(content), nrows=0).columns:
                seen.setdefault(column, []).append(name)
    unexplained = {column: names[:2] for column, names in seen.items() if not release_notes.explained(column)}
    if unexplained:
        raise ValueError(f"columns without an explanation: {unexplained}")
    return seen


def file_table(files):
    notes, seen = release_notes.described(), columns_of(files)
    lines = ["| Path | Content | Period | Rows |", "|---|---|---|---|"]
    lines += [f"| `{name}` | {notes[name][0]} | {notes[name][1]} | {rows_of(name, content)} |" for name, content in files.items()]
    lines += ["", "### Columns", "", "Columns whose names are not clear alone. Columns ending in `_2018_2025` repeat the column of the same name for the first eight summers.", "", "| Column | Meaning |", "|---|---|"]
    lines += [f"| `{column}` | {text} |" for column, text in release_notes.COLUMNS.items() if column in seen]
    lines += ["", "### Codes", "", "| Code | Meaning |", "|---|---|"]
    lines += [f"| {code} | {text} |" for code, text in release_notes.CODES]
    return "\n".join(lines)


def readme(files):
    text = config.REL_README_SOURCE.read_text(encoding="utf-8").replace("{{FILE_TABLE}}", file_table(files))
    if "{{" in text:
        raise ValueError("a placeholder of the data readme is not filled")
    return text.encode("utf-8")


def write_zip(files, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    with zipfile.ZipFile(tmp_path, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as target:
        for name, content in files.items():
            entry = zipfile.ZipInfo(name, STAMP)
            entry.compress_type = zipfile.ZIP_DEFLATED
            entry.external_attr = 0o644 << 16
            target.writestr(entry, content)
    tmp_path.replace(path)


def build():
    files = packaged_files()
    files = {README_NAME: readme(files), **files}
    sums = "".join(f"{hashlib.sha256(content).hexdigest()}  {name}\n" for name, content in files.items())
    files[CHECKSUM_NAME] = sums.encode("utf-8")
    write_zip(files, config.REL_ZIP_PATH)
    return files


def main():
    frame, _, _ = run_summer_2026.combined_frame()
    if all(path.exists() for path in ORIGINALS):
        release_inputs.build_small_tables(frame)
    run_paper_figures.write_source_data(frame)
    files = build()
    size = config.REL_ZIP_PATH.stat().st_size
    print(f"{config.REL_ZIP_PATH.relative_to(config.REPO_ROOT)}: {len(files)} files, {sum(map(len, files.values())) / 1e6:.1f} MB unpacked, {size / 1e6:.1f} MB packed")


if __name__ == "__main__":
    main()
