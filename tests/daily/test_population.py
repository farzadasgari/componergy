import math

import pytest

from componergy.daily.data import population

CONTENT = (
    "﻿STATEFP,COUNTYFP,TRACTCE,BLKGRPCE,POPULATION,LATITUDE,LONGITUDE\n"
    "06,001,400100,1,1500,+37.8000000,-122.2500000\n"
    "06,003,000100,2,0,,\n"
)


@pytest.fixture
def sample(tmp_path):
    path = tmp_path / "bg.txt"
    path.write_bytes(CONTENT.encode("utf-8"))
    return path


def test_parses_bom_normal_and_zero_rows(sample):
    df = population.load_ca_block_groups(sample)
    assert list(df.columns) == [
        "STATEFP",
        "COUNTYFP",
        "TRACTCE",
        "BLKGRPCE",
        "POPULATION",
        "LATITUDE",
        "LONGITUDE",
    ]
    assert len(df) == 2
    assert df["POPULATION"].tolist() == [1500, 0]
    assert df["POPULATION"].dtype.kind == "i"
    assert df["STATEFP"].tolist() == ["06", "06"]
    assert df["COUNTYFP"].tolist() == ["001", "003"]
    assert df["LATITUDE"].dtype.kind == "f"
    assert df["LATITUDE"].iloc[0] == pytest.approx(37.8)
    assert df["LONGITUDE"].iloc[0] == pytest.approx(-122.25)
    assert math.isnan(df["LATITUDE"].iloc[1])
    assert math.isnan(df["LONGITUDE"].iloc[1])


def test_check_summary(sample):
    summary = population.check_block_groups(population.load_ca_block_groups(sample))
    assert summary["rows"] == 2
    assert summary["total_population"] == 1500
    assert summary["zero_population_rows"] == 1
    assert summary["missing_coordinate_rows"] == 1
    assert summary["missing_coordinate_nonzero_population_rows"] == 0


def test_check_stops_when_populated_row_lacks_coordinates(tmp_path):
    path = tmp_path / "bg.txt"
    path.write_text(
        "STATEFP,COUNTYFP,TRACTCE,BLKGRPCE,POPULATION,LATITUDE,LONGITUDE\n"
        "06,001,400100,1,10,,\n",
        encoding="utf-8",
    )
    with pytest.raises(population.PopulationCheckError):
        population.check_block_groups(population.load_ca_block_groups(path))
