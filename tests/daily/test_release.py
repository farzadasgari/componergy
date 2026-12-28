import io
import json
import re
import zipfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from componergy.daily import config, plotting, release_inputs, release_notes, supplement_source
from componergy.daily.models import paper_numbers
from scripts.daily import run_data_package, run_reproduce, run_summer_2026, run_supplement_figures

packed = pytest.mark.skipif(bool(release_inputs.missing_inputs()), reason="the data package is not unpacked")
zipped = pytest.mark.skipif(not config.REL_ZIP_PATH.exists(), reason="the data package has not been built")
plants = pytest.mark.skipif(not (paper_numbers.eia860.EXTRACT_DIR / paper_numbers.PLANT_WORKBOOK).exists(), reason="the original EIA-860 workbooks are not on disk")
maps = pytest.mark.skipif(not (config.P1_STATE_PATH.exists() and config.P1_REGIONS_PATH.exists()), reason="the original boundary files are not on disk")
EXACT = {"rtol": 0, "atol": 1e-12}


@pytest.fixture(scope="module")
def frame():
    return run_summer_2026.combined_frame()[0]


@pytest.fixture(scope="module")
def tables(frame):
    return {name: build(frame) for name, build in supplement_source.SUPPLEMENT.items()}


@pytest.fixture
def drawn():
    pages = []

    def draw(name):
        with plotting.styled():
            pages.append(run_supplement_figures.FIGURES[name]())
        return pages[-1].figure

    yield draw
    for page in pages:
        plt.close(page.figure)


def meshes(figure):
    return [item for axis in figure.axes for item in axis.collections if type(item).__name__ == "QuadMesh" and item.get_array().size > 1000]


def cells(mesh):
    return np.sort(np.ma.masked_invalid(mesh.get_array()).compressed())


def bars(axis):
    return [patch.get_height() for patch in axis.patches[::2]]


def test_every_result_table_and_panel_is_described():
    names = release_notes.described()
    for path in (*release_inputs.INPUTS, *config.R1_TABLE_PATHS.values(), *config.P1_TABLE_PATHS.values(), config.F1_ROBUSTNESS_PATH):
        assert path.relative_to(config.REPO_ROOT).as_posix() in names
    assert not [name for name in names if "/raw/" in name or name.endswith(".nc") or "county" in name or "cdec" in name]


def test_reproduce_stops_without_the_package(monkeypatch, tmp_path):
    monkeypatch.setattr(release_inputs, "INPUTS", (config.REPO_ROOT / "data" / "absent.csv",))
    monkeypatch.setattr(run_reproduce, "STEPS", (("never", lambda: pytest.fail("a step ran without data")),))
    with pytest.raises(SystemExit, match="absent.csv"):
        run_reproduce.main()


@packed
def test_one_table_for_every_supplementary_panel(tables):
    names = {f"{name}_{letter}" if letter else name for name, parts in tables.items() for letter in parts}
    assert names == set(supplement_source.NOTES)
    assert not any("county" in column.lower() for parts in tables.values() for table in parts.values() for column in table.columns)


@packed
def test_maps_and_grids_hold_the_drawn_values(tables, drawn):
    letters = {"si3_monthly_trends": "def", "si4_latitude_by_year": "abc", "si5_longitude_by_year": "abc", "si10_regions_over_time": "abcd"}
    for name, panels in letters.items():
        found = meshes(drawn(name))
        assert len(found) == len(panels)
        for mesh, letter in zip(found, panels):
            assert np.allclose(cells(mesh), np.sort(tables[name.split("_")[0]][letter].iloc[:, -1].dropna()), **EXACT)


@packed
def test_monthly_signals_hold_the_drawn_values(tables, drawn):
    axes = [axis for axis in drawn("si3_monthly_trends").axes if axis.get_ylabel() in supplement_source.INDICES]
    for axis, letter in zip(axes, "abc", strict=True):
        table = tables["si3"][letter]
        ends = [segment[1, 1] for segment in axis.collections[0].get_segments()]
        assert np.allclose(ends, table.iloc[:, 1].dropna(), **EXACT)
        mean, trend = axis.lines[1].get_ydata(), axis.lines[-1].get_ydata()
        assert np.allclose(np.asarray(mean)[~np.isnan(mean)], table["mean_12_months"].dropna(), **EXACT)
        assert np.allclose(trend, table["linear_trend"].dropna(), **EXACT)


@packed
def test_sites_hold_the_drawn_values(tables, drawn):
    axes = [axis for axis in drawn("si6_six_sites").axes if axis.collections and len(axis.collections[0].get_offsets()) > 100]
    for axis, table in zip(axes, tables["si6"].values(), strict=True):
        dots = axis.collections[0]
        found = np.column_stack([dots.get_offsets(), dots.get_array()])
        expected = table[["sti", "sapei", "scdhi"]].to_numpy()
        assert np.allclose(found[np.lexsort(found.T)], expected[np.lexsort(expected.T)], **EXACT)


@packed
def test_generation_holds_the_drawn_values(tables, drawn):
    figure = drawn("si7_generation_mix")
    shares, changes = figure.axes[0], figure.axes[1]
    ends = {tuple(np.round(line.get_ydata(), 9)) for line in shares.lines if len(line.get_ydata()) > 100}
    assert ends == {tuple(np.round(tables["si7"]["a"][f"{name}_percent"], 9)) for name in supplement_source.SOURCES.values()}
    assert np.allclose(bars(changes), tables["si7"]["b"]["change_sd"], **EXACT)
    axes = drawn("si8_fossil_and_hydro").axes
    for i, (first, second) in enumerate(("ab", "cd")):
        lines = axes[2 * i].lines
        assert np.allclose(lines[0].get_ydata(), tables["si8"][first].iloc[:, 1], **EXACT)
        assert np.allclose(lines[-1].get_ydata(), tables["si8"][first]["linear_trend_percent"], **EXACT)
        assert np.allclose(bars(axes[2 * i + 1]), tables["si8"][second]["change_sd"], **EXACT)


@packed
def test_demand_holds_the_drawn_values(tables, drawn):
    dots = [item for axis in drawn("si9_regional_demand").axes for item in axis.collections if type(item).__name__ == "PathCollection" and item.get_array() is not None]
    assert np.allclose(np.sort(np.concatenate([item.get_array() for item in dots])), np.sort(tables["si9"]["d"]["change_sd"]), **EXACT)
    axis = next(axis for axis in drawn("si11_sectors").axes if axis.get_xlabel() == "Change in demand (%)")
    points = [item.get_offsets()[0, 0] for item in axis.collections if type(item).__name__ == "PathCollection"]
    spans = [item.get_segments()[0][:, 0] for item in axis.collections if type(item).__name__ == "LineCollection"]
    table = tables["si11"]["b"]
    assert np.allclose(np.sort(points), np.sort(table["change_percent"]), **EXACT)
    assert np.allclose(np.sort(np.ravel(spans)), np.sort(table[["low_percent", "high_percent"]].to_numpy().ravel()), **EXACT)
    shares = drawn("si12_high_demand_overlap").axes[0].collections[0]
    assert np.allclose(cells(shares), np.sort(tables["si12"][""]["share_of_hot_and_dry_months"]), **EXACT)


@packed
@plants
def test_small_fleet_table_equals_the_workbooks():
    first, second = paper_numbers.fleet_numbers(paper_numbers.original_fleet()), paper_numbers.fleet_numbers(paper_numbers.load_fleet())
    for expected, found in zip(first, second, strict=True):
        pd.testing.assert_frame_equal(found.reset_index(drop=True), expected.reset_index(drop=True), check_dtype=False, check_exact=True)


@packed
@maps
def test_small_outlines_equal_the_boundary_files():
    assert np.array_equal(plotting.state_outline().get_coordinates(), plotting.original_outline().get_coordinates())
    regions = plotting.original_regions().set_index("Region")
    assert list(plotting.climate_regions().index) == list(regions.index)
    assert np.array_equal(plotting.climate_regions().get_coordinates(), regions.get_coordinates())


@packed
def test_changed_grid_days_are_refused(frame, tmp_path, monkeypatch):
    checks = json.loads(config.REL_CHECKS_PATH.read_text(encoding="utf-8"))
    checks["grids"]["hottest_day"] = "2020-09-06"
    path = tmp_path / "checks.json"
    path.write_text(json.dumps(checks), encoding="utf-8")
    monkeypatch.setattr(config, "REL_CHECKS_PATH", path)
    with pytest.raises(ValueError, match="other days"):
        paper_numbers.climate_grids(frame)


@zipped
def test_package_is_complete_and_free_of_reservoir_and_county_data():
    with zipfile.ZipFile(config.REL_ZIP_PATH) as stored:
        names = set(stored.namelist())
        assert names == {*release_notes.described(), run_data_package.README_NAME, run_data_package.CHECKSUM_NAME}
        sums = dict(reversed(line.split("  ")) for line in stored.read(run_data_package.CHECKSUM_NAME).decode().splitlines())
        assert set(sums) == names - {run_data_package.CHECKSUM_NAME}
        for name, value in sums.items():
            content = stored.read(name)
            assert run_data_package.hashlib.sha256(content).hexdigest() == value
            if name.endswith(".csv"):
                columns = pd.read_csv(io.BytesIO(content), nrows=0).columns
                assert not {*run_data_package.RESERVOIR_COLUMNS, "CountyName", "county"} & set(columns)
        text = stored.read(run_data_package.README_NAME).decode("utf-8")
    assert not re.search(r"\{\{\w+\}\}", text)
    assert all(f"`{name}`" in text for name in release_notes.described())


@zipped
def test_package_holds_the_design_and_simulation_tables_as_they_are():
    assert len(release_notes.DESIGN_TABLES) == 9
    with zipfile.ZipFile(config.REL_ZIP_PATH) as stored:
        for name in release_notes.DESIGN_TABLES:
            path = config.OUT_TABLES / f"{name}.csv"
            relative = path.relative_to(config.REPO_ROOT).as_posix()
            assert stored.read(relative) == path.read_bytes()
            assert "not rebuilt" in release_notes.described()[relative][0]
        assert not [name for name in stored.namelist() if name.endswith(".npz")]


@zipped
def test_package_holds_only_the_gas_prices_that_the_paper_needs():
    name = config.GAS_PRICE_PATH.relative_to(config.REPO_ROOT).as_posix()
    with zipfile.ZipFile(config.REL_ZIP_PATH) as stored:
        packed_rows = pd.read_csv(io.BytesIO(stored.read(name)))
    first, last = run_data_package.GAS_PRICE_DAYS
    full = pd.read_csv(config.GAS_PRICE_PATH)
    assert (packed_rows["date"].iloc[0], packed_rows["date"].iloc[-1]) == (first, last)
    assert release_notes.described()[name][1] == f"{first} to {last}"
    pd.testing.assert_frame_equal(packed_rows, full[full["date"].between(first, last)].reset_index(drop=True), check_exact=True)
