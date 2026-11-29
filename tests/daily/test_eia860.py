import openpyxl
import pandas as pd
import pytest

from componergy.daily.data import eia860

HEADERS = [
    "Utility ID",
    "Plant Code",
    "State",
    "Generator ID",
    "Technology",
    "Prime Mover",
    "Nameplate Capacity (MW)",
    "Summer Capacity (MW)",
    "Winter Capacity (MW)",
    "Status",
    "Operating Month",
    "Operating Year",
    "Energy Source 1",
]


def make_workbook(path, leading_rows=1):
    workbook = openpyxl.Workbook()
    operable = workbook.active
    operable.title = "Operable"
    for i in range(leading_rows):
        operable.append(["Title row" if i == 0 else None])
    operable.append(HEADERS)
    operable.append([1, 10, "CA", "G1", "Solar Photovoltaic", "PV", 50.0, 45.0, 45.0, "OP", 3, 2015, "SUN"])
    operable.append([1, 11, "NV", "G2", "Solar Photovoltaic", "PV", 20.0, 18.0, 18.0, "OP", 4, 2016, "SUN"])
    retired = workbook.create_sheet("Retired and Canceled")
    retired.append(["Another title"])
    retired.append(HEADERS + ["Retirement Month", "Retirement Year"])
    retired.append([2, 12, "CA", "G3", "Nuclear", "ST", 1000.0, 900.0, 900.0, "RE", 1, 1980, "NUC", 6, 2020])
    workbook.save(path)


def test_header_row_found_not_hard_coded(tmp_path):
    first = tmp_path / "a.xlsx"
    second = tmp_path / "b.xlsx"
    make_workbook(first, leading_rows=1)
    make_workbook(second, leading_rows=4)
    assert eia860.find_header_row(first, "Operable") == 1
    assert eia860.find_header_row(second, "Operable") == 4


def test_header_row_missing_raises(tmp_path):
    path = tmp_path / "c.xlsx"
    workbook = openpyxl.Workbook()
    workbook.active.append(["nothing here"])
    workbook.save(path)
    with pytest.raises(eia860.HeaderNotFoundError):
        eia860.find_header_row(path, workbook.active.title)


def test_read_sheet_uses_found_header(tmp_path):
    path = tmp_path / "a.xlsx"
    make_workbook(path)
    df, header_row = eia860.read_sheet(path, "Operable")
    assert header_row == 1
    assert "Plant Code" in df.columns
    assert len(df) == 2


def test_build_ca_generators(tmp_path, monkeypatch):
    path = tmp_path / "gen.xlsx"
    make_workbook(path)
    out_path = tmp_path / "out" / "ca.csv"
    monkeypatch.setattr(eia860, "OUT_PATH", out_path)
    result, columns_used = eia860.build_ca_generators(path)
    assert list(result.columns) == eia860.OUTPUT_COLUMNS
    assert result["generator_id"].tolist() == ["G1", "G3"]
    assert result["source_sheet"].tolist() == ["operable", "retired_and_canceled"]
    assert result["nameplate_mw"].tolist() == [50.0, 1000.0]
    assert pd.isna(result["retirement_year"].iloc[0])
    assert result["retirement_year"].iloc[1] == 2020
    assert columns_used["Operable"]["columns"]["retirement_year"] is None
    assert columns_used["Retired and Canceled"]["columns"]["retirement_year"] == "Retirement Year"
    assert out_path.exists()
    assert not out_path.with_name(out_path.name + ".tmp").exists()


def test_extract_zip_rejects_path_traversal(tmp_path):
    import zipfile

    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("../evil.txt", "x")
    with pytest.raises(ValueError):
        eia860.extract_zip(archive, tmp_path / "out")
