import ast
import io
import json
import socket
import tokenize
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from componergy.daily import config
from componergy.daily.data import cdec


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("network access attempted")

    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)


def row(station="SHA", duration="D", sensor="15", day="20200101 0000", obs=None, value="100", flag="", units="AF"):
    value = f'"{value}"' if "," in value else value
    return ",".join([station, duration, sensor, "STORAGE", day, obs or day, value, flag, units])


def write_csv(path, rows, header=cdec.HEADER):
    path.write_text("\r\n".join([",".join(header)] + rows) + "\r\n", encoding="utf-8")
    return path


def daily(values, start="2000-01-01"):
    return pd.Series(np.asarray(values, dtype="float64"), index=pd.date_range(start, periods=len(values)), name="X")


def test_t1_header_and_unit_guards(tmp_path):
    good = write_csv(tmp_path / "SHA.csv", [row(), row(day="20200102 0000", value="---", units="---")])
    cdec.check_header(good)
    frame, info = cdec.load_station(good, "SHA")
    assert frame.at[pd.Timestamp("2020-01-01"), "value"] == 100
    assert info["rows"] == 2 and info["missing_value_rows"] == 1
    assert len(frame) == len(cdec.DAYS)
    wrong = write_csv(tmp_path / "bad.csv", [row()], header=cdec.HEADER[:-1] + ["UNIT"])
    with pytest.raises(cdec.StopCondition, match="header"):
        cdec.check_header(wrong)
    for kwargs in ({"units": "CFS"}, {"units": ""}, {"units": "---"}, {"station": "ORO"}, {"duration": "H"}, {"sensor": "6"}):
        path = write_csv(tmp_path / "SHA.csv", [row(**kwargs)])
        with pytest.raises(cdec.StopCondition):
            cdec.load_station(path, "SHA")


def test_t1_duplicate_days(tmp_path):
    same = write_csv(tmp_path / "SHA.csv", [row(), row(obs="20200102 0000")])
    frame, info = cdec.load_station(same, "SHA")
    assert info["duplicate_rows_collapsed"] == 1 and frame["value"].notna().sum() == 1
    differing = write_csv(tmp_path / "SHA.csv", [row(), row(value="101")])
    with pytest.raises(cdec.StopCondition, match="duplicate"):
        cdec.load_station(differing, "SHA")


def test_t2_r7_guard_reads_no_value(tmp_path, monkeypatch):
    late = write_csv(tmp_path / "ORO.csv", [row("ORO", day="20260101 0000", value="7654321")])
    fine = write_csv(tmp_path / "SHA.csv", [row(day="20251231 0000", obs="20260101 0000")])

    def forbidden(*args, **kwargs):
        raise AssertionError("values were read")

    monkeypatch.setattr(cdec, "read_table", forbidden)
    monkeypatch.setattr(cdec, "load_station", forbidden)
    assert cdec.date_guard([fine]) == {"SHA": 1}
    assert list(cdec.read_dates(late).columns) == ["DATE TIME", "OBS DATE"]
    with pytest.raises(cdec.StopCondition) as error:
        cdec.date_guard([fine, late])
    message = str(error.value)
    assert "ORO.csv" in message and "2026-01-01" in message
    assert "7654321" not in message and "SHA.csv" not in message
    obs_late = write_csv(tmp_path / "BER.csv", [row("BER", day="20251231 0000", obs="20260102 0000")])
    with pytest.raises(cdec.StopCondition, match="BER.csv: 2026-01-02"):
        cdec.date_guard([obs_late])


def test_t3_extra_or_missing_csv_stops(tmp_path):
    for station in cdec.FILE_IDS:
        (tmp_path / f"{station}.csv").write_text("x")
    assert len(cdec.check_file_set(tmp_path)) == 42
    extra = tmp_path / "ORO_early.csv"
    extra.write_text("x")
    with pytest.raises(cdec.StopCondition, match="ORO_early"):
        cdec.check_file_set(tmp_path)
    extra.unlink()
    (tmp_path / "SWV.csv").unlink()
    with pytest.raises(cdec.StopCondition, match="SWV"):
        cdec.check_file_set(tmp_path)


def test_t3_manifest_is_written_once_and_stops_on_change(tmp_path):
    raw = tmp_path / "raw"
    (raw / "meta").mkdir(parents=True)
    (raw / "SHA.csv").write_text("a")
    (raw / "meta" / "r.pdf").write_text("b")
    manifest = tmp_path / "manifest.json"
    entries = cdec.manifest_entries(raw)
    assert len(entries) == 2 and entries[0]["access"] == "manual browser download"
    assert cdec.write_manifest(entries, manifest) is True
    before = manifest.read_bytes()
    assert cdec.write_manifest(cdec.manifest_entries(raw), manifest) is False
    assert manifest.read_bytes() == before
    (raw / "SHA.csv").write_text("c")
    with pytest.raises(cdec.StopCondition, match="SHA.csv"):
        cdec.write_manifest(cdec.manifest_entries(raw), manifest)


def test_t4_value_parsing_and_non_positive():
    day = pd.Timestamp("2000-01-01")
    assert cdec.parse_value("1,234,567", "X", day) == 1234567
    assert np.isnan(cdec.parse_value("---", "X", day))
    assert np.isnan(cdec.parse_value("", "X", day))
    for text in ("abc", "nan", "inf", "1e5"):
        with pytest.raises(cdec.StopCondition):
            cdec.parse_value(text, "X", day)
    values, step, counts, _ = cdec.clean_series(daily([1000, -9999, 1000, -5, 1000, 0, 1000]))
    assert (counts["cln2_minus9999"], counts["cln2_other_negative"], counts["cln2_zero"]) == (1, 1, 1)
    assert step.tolist() == ["", "CLN2", "", "CLN2", "", "CLN2", ""]
    assert values.notna().sum() == 4


def test_t5_low_and_high_rules_keep_real_extremes():
    base = np.full(2000, 1000.0)
    drawdown = np.concatenate([np.linspace(1000, 100, 200), np.linspace(100, 1000, 200)])
    flood = np.concatenate([np.linspace(1000, 1300, 30), np.linspace(1300, 1000, 30)])
    series = daily(np.concatenate([base, drawdown, base, flood, base]))
    values, step, counts, _ = cdec.clean_series(series)
    assert counts["cln3"] == counts["cln4"] == counts["cln5"] == 0
    assert values.min() == 100 and values.max() == 1300
    series.iloc[10] = 1.0
    series.iloc[20] = 99999.0
    values, step, counts, _ = cdec.clean_series(series)
    assert step.iloc[10] == "CLN3" and step.iloc[20] == "CLN4"


def test_t6_spikes():
    spread = 1000.0
    one = cdec.spike_mask([500, 500, 900, 500, 500], spread)
    assert one.tolist() == [False, False, True, False, False]
    two = cdec.spike_mask([500, 500, 100, 120, 500, 500], spread)
    assert two.tolist() == [False, False, True, True, False, False]
    assert not cdec.spike_mask([500, 500, 900, 900, 900, 500, 500], spread).any()
    assert not cdec.spike_mask([500, 500, 900, 900, 900], spread).any()
    assert not cdec.spike_mask([900, 500, 500, 500, 900], spread).any()
    assert not cdec.spike_mask([500, 900, 100, 500], spread).any()
    assert not cdec.spike_mask([500, 900, 600], spread).any()
    base = list(np.linspace(100, 1100, 400))
    base[200] += 400
    values, step, counts, _ = cdec.clean_series(daily(base))
    assert counts["cln5"] == 1 and step.iloc[200] == "CLN5"


def test_t7_forward_fill_is_causal():
    series = daily([10, 11] + [np.nan] * 7 + [50] + [np.nan] * 8 + [60, np.nan])
    filled, flags = cdec.forward_fill(series)
    assert filled.iloc[2:9].tolist() == [11.0] * 7 and flags.iloc[2:9].all()
    assert filled.iloc[10:17].tolist() == [50.0] * 7 and flags.iloc[10:17].all()
    assert np.isnan(filled.iloc[17]) and not flags.iloc[17]
    assert filled.iloc[-1] == 60 and flags.iloc[-1]
    assert np.isnan(cdec.forward_fill(daily([np.nan, 5]))[0].iloc[0])
    changed = series.copy()
    changed.iloc[9] = 9999
    again, _ = cdec.forward_fill(changed)
    assert again.iloc[2:9].tolist() == filled.iloc[2:9].tolist()
    linear = cdec.linear_fill(series)
    assert linear.iloc[2] == pytest.approx(11 + 39 / 8)
    assert linear.iloc[10:18].isna().all() and np.isnan(linear.iloc[-1])
    assert not np.allclose(linear.iloc[2:9], filled.iloc[2:9])


def test_t8_mask_inside_outside_boundary():
    mask = gpd.GeoDataFrame({"huc4": ["1802", "1803"]}, geometry=[box(-121, 36, -120, 37), box(-121, 37, -120, 38)], crs=4326)
    stations = pd.DataFrame(
        {
            "station_id": ["AAA", "BBB", "CCC", "DDD", "EEE"],
            "latitude": [36.5, 39.0, 36.5, 37.0, np.nan],
            "longitude": [-120.5, -120.5, -121.0, -120.5, np.nan],
        }
    )
    out = cdec.mask_test(stations, mask)
    assert out["in_mask"].iloc[:4].tolist() == [True, False, False, True]
    assert pd.isna(out["in_mask"].iloc[4])
    assert out["huc4"].iloc[0] == "1802" and out["huc4"].iloc[1] == ""
    km = out["km_to_mask_boundary"]
    assert km.iloc[0] < 0 < km.iloc[1] and km.iloc[2] == pytest.approx(0, abs=0.01)


def test_t9_baseline_branches_and_tie():
    share = {year: 1.0 for year in range(1990, 2026)}
    assert cdec.choose_baseline(share) == ((1991, 2020), "default_1991_2020")
    share[2000] = 0.5
    assert cdec.choose_baseline(share) == ((2001, 2025), "longest_run")
    tie = {year: 1.0 for year in range(1970, 2026)}
    tie.update({1995: 0.0, 1969: 0.0})
    for year in range(2021, 2026):
        tie[year] = 1.0
    assert cdec.choose_baseline(tie) == ((1996, 2025), "longest_run")
    equal = {year: 1.0 for year in range(1980, 2026)}
    equal.update({1980: 0.0, 2001: 0.0, 2022: 0.0})
    assert cdec.choose_baseline(equal) == ((2002, 2021), "longest_run")
    two = {year: 0.0 for year in range(1960, 2026)}
    for year in list(range(1970, 1990)) + list(range(2000, 2020)):
        two[year] = 1.0
    assert cdec.choose_baseline(two) == ((2000, 2019), "longest_run")
    assert cdec.choose_baseline({year: 0.0 for year in range(1990, 2026)}) == (None, "none")


def panel_frame():
    return pd.DataFrame({s: np.ones(len(cdec.DAYS)) for s in cdec.PRODUCT_IDS}, index=cdec.DAYS)


def test_t10_admission_and_joint_check():
    frame = panel_frame()
    frame.loc["2010-01-01":"2010-01-10", "UNV"] = np.nan
    frame.loc["2010-02-01":"2010-02-03", "WHI"] = np.nan
    in_mask = {s: True for s in cdec.PRODUCT_IDS}
    in_mask["HHL"] = False
    main, dropped = cdec.admit(frame, in_mask)
    assert {d["station"] for d in dropped} == {"UNV", "HHL"}
    assert "WHI" in main and len(main) == 38
    assert cdec.passes_years(cdec.yearly_share(frame, main), cdec.ADMISSION_YEARS)
    frame.loc["2011-03-01":"2011-03-03", "BLB"] = np.nan
    frame.loc["2011-04-01":"2011-04-03", "FMD"] = np.nan
    assert not cdec.passes_years(cdec.yearly_share(frame, main), cdec.ADMISSION_YEARS)
    frame.loc["2015-01-01":"2015-01-31", "SHA"] = np.nan
    with pytest.raises(cdec.StopCondition, match="SHA"):
        cdec.admit(frame, in_mask)


def test_t11_totals():
    cleaned = panel_frame()
    cleaned[cdec.SNL] = 1000.0
    cleaned.loc["2005-01-01", "UNV"] = np.nan
    cleaned.loc["2006-01-01":"2006-01-20", "ORO"] = np.nan
    pairs = {s: cdec.forward_fill(cleaned[s]) for s in cleaned}
    filled = pd.DataFrame({s: v[0] for s, v in pairs.items()})
    flags = pd.DataFrame({s: v[1] for s, v in pairs.items()}).astype("int8")
    in_mask = {s: True for s in cdec.PRODUCT_IDS}
    members = cdec.total_members(list(cdec.PANEL), in_mask)
    totals, _ = cdec.build_totals(cleaned, filled, flags, members)
    assert totals.at["2005-01-01", "total_af"] == 40
    assert totals.at["2005-01-01", "n_filled"] == 1
    assert np.isnan(totals.at["2005-01-01", "total_af_nofill"])
    assert totals.at["2006-01-05", "total_af"] == 40
    assert np.isnan(totals.at["2006-01-10", "total_af"])
    assert totals.at["2006-01-10", "n_reporting"] == 39
    assert totals.at["2006-01-10", "total_af_groupA_noBER_ff31"] == 12
    assert totals.at["2007-01-01", "total_af"] == 40
    assert totals.at["2007-01-01", "total_af_plusSNL"] == 1040
    assert totals.at["2007-01-01", "total_af_noISB_SCC"] == 38
    assert totals.at["2007-01-01", "total_af_panel24"] == 24
    for name, listed in members.items():
        assert cdec.SWV not in listed
        assert not set(listed) & set(cdec.SAN_LUIS_DUPLICATES)
        assert (cdec.SNL in listed) == (name == "total_af_plusSNL")
    assert "BER" not in members["total_af_groupA_noBER_ff31"]
    assert not set(cdec.FILE_IDS) & set(cdec.SAN_LUIS_DUPLICATES)
    assert len(cdec.FILE_IDS) == 42 and len(cdec.PANEL) == 40


SOURCES = [
    config.REPO_ROOT / "src" / "componergy" / "daily" / "data" / "cdec.py",
    config.REPO_ROOT / "scripts" / "daily" / "run_cdec.py",
    Path(__file__),
]
NETWORK = {"requests", "urllib", "urllib3", "http", "httpx", "socket", "ftplib", "aiohttp", "smtplib"}


def test_t12_no_comments_docstrings_or_network_imports():
    for path in SOURCES:
        text = path.read_text(encoding="utf-8")
        tokens = tokenize.generate_tokens(io.StringIO(text).readline)
        assert not [t for t in tokens if t.type == tokenize.COMMENT], path
        tree = ast.parse(text)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                assert ast.get_docstring(node) is None, path
        if path == Path(__file__):
            continue
        names = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names += [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names += [node.module or ""] + [a.name for a in node.names]
        assert not {n.split(".")[0] for n in names} & NETWORK, path
        assert not [n for n in names if n.split(".")[-1] == "fetch"], path


REPORT_SAMPLE = "\n".join(
    [
        "                                  SORTED NORTH TO SOUTH BY RIVER BASIN",
        "STATION                    ID             LATITUDE   LONGITUDE COUNTY          OPERATOR AGENCY",
        "                                 (FEET)",
        " EAST BAY",
        "",
        "                                                               CONTRA",
        "BRIONES DAM                BIO     588 37.915100-122.207001                    East Bay Municipal Utility District",
        "                                                               COSTA",
        "SAN ANTONIO RESERVOIR,",
        "                           SAT     468 37.573002 121.848000    ALAMEDA         San Francisco County",
        "ALAMEDA CO",
    ]
)


def test_station_report_parser():
    stations, problems = cdec.parse_station_report(REPORT_SAMPLE)
    assert problems == []
    assert stations["station_id"].tolist() == ["BIO", "SAT"]
    assert stations["county"].tolist() == ["CONTRA COSTA", "ALAMEDA"]
    assert stations["name"].tolist() == ["BRIONES DAM", "SAN ANTONIO RESERVOIR, ALAMEDA CO"]
    assert stations["river_basin"].tolist() == ["EAST BAY", "EAST BAY"]
    fixed, notes = cdec.fix_coordinates(stations)
    assert fixed["longitude"].iloc[1] == pytest.approx(-121.848) and len(notes) == 1
    _, bad = cdec.parse_station_report(REPORT_SAMPLE + "\nODD ROW ABCD 12 37.5000-121.5000")
    assert bad


def test_t15t_causal_fill_limits():
    series = daily([np.nan, np.nan, 10] + [np.nan] * 7 + [20] + [np.nan] * 8 + [30])
    filled, flags = cdec.forward_fill(series)
    assert filled.iloc[:2].isna().all() and not flags.iloc[:2].any()
    assert filled.iloc[3:10].tolist() == [10.0] * 7 and flags.iloc[3:10].all()
    assert filled.iloc[11:18].tolist() == [20.0] * 7 and flags.iloc[11:18].all()
    assert np.isnan(filled.iloc[18]) and not flags.iloc[18]
    assert filled.iloc[19] == 30


def test_t15t_causality_on_cut_series():
    random = np.random.default_rng(1)
    values = random.uniform(1, 100, 1500)
    for start, length in zip(random.integers(0, 1480, 90), random.integers(1, 20, 90)):
        values[start : start + length] = np.nan
    series = daily(values)
    cuts = random.choice(np.arange(1, len(series)), 60, replace=False)
    full, flags = cdec.forward_fill(series)
    for d in cuts:
        part, part_flags = cdec.forward_fill(series.iloc[:d])
        assert part.equals(full.iloc[:d]) and part_flags.equals(flags.iloc[:d])
    assert cdec.causality_failures(series, cuts) == []


RES_SAMPLE = "\n".join(
    [
        "Ending at midnight - 01/02/2000",
        "                                                        WATER STORAGE",
        "   Reservoir             Capacity       Elevation    Storage",
        "                 StaID",
        "    Name                   (AF)            (FT)        (AF)",
        "MERCED RIVER",
        "MC CLURE",
        "               EXC       1,111,000          ---      987,654          9",
        "(EXCHEQUER)",
        "\f                                                        WATER STORAGE",
        "   Reservoir             Capacity       Elevation    Storage",
        "                 StaID",
        "TUOLUMNE RIVER",
        "CHERRY",
        "               CHV        222,000           ---    876,543        -999",
        "VALLEY",
        "DON PEDRO      DNP       3,333,000      765.43 2,345,678          9",
        "SOUTH COAST",
        "PYRAMID          PYM      444,000      9,999.99    345,678",
    ]
)


def test_t16t_res_parser_on_synthetic_layout():
    frame = cdec.parse_res_report(RES_SAMPLE)
    assert frame["sta_id"].tolist() == ["EXC", "CHV", "DNP", "PYM"]
    assert frame["capacity_af"].tolist() == [1111000, 222000, 3333000, 444000]
    assert frame["basin_heading"].tolist() == ["MERCED RIVER", "TUOLUMNE RIVER", "TUOLUMNE RIVER", "SOUTH COAST"]
    with pytest.raises(cdec.StopCondition, match="unparsed") as error:
        cdec.parse_res_report(RES_SAMPLE + "\nODD ROW ABCD     555,000    765,432")
    assert "765,432" not in str(error.value)
    with pytest.raises(cdec.StopCondition, match="repeated"):
        cdec.parse_res_report(RES_SAMPLE + "\nDON PEDRO      DNP       3,333,000")


def test_t17t_res_parser_returns_only_id_capacity_and_basin():
    frame = cdec.parse_res_report(RES_SAMPLE)
    assert list(frame.columns) == ["sta_id", "capacity_af", "basin_heading"]
    kept = frame.to_csv(index=False).replace(",", "")
    for hidden in ("987654", "876543", "2345678", "765.43", "345678\n"):
        assert hidden not in kept


@pytest.mark.skipif(not cdec.RES_PDF.exists(), reason="RES report absent")
def test_t16t_res_parser_on_real_report():
    frame = cdec.parse_res_report(cdec.pdf_text(cdec.RES_PDF)).set_index("sta_id")
    assert {s: int(frame.at[s, "capacity_af"]) for s in cdec.RES_SPOT_VALUES} == {
        "SHA": 4552000, "ORO": 3424753, "CHV": 273500, "EXC": 1024600, "SNL": 2041000,
    }


def test_t18t_file_set_of_42(tmp_path):
    for station in cdec.FILE_IDS:
        (tmp_path / f"{station}.csv").write_text("x")
    assert len(cdec.check_file_set(tmp_path)) == 42
    assert len(cdec.GROUP_C) == 13 and set(cdec.GROUP_C) <= set(cdec.FILE_IDS)
    for station in cdec.GROUP_C:
        (tmp_path / f"{station}.csv").unlink()
        with pytest.raises(cdec.StopCondition, match=station):
            cdec.check_file_set(tmp_path)
        (tmp_path / f"{station}.csv").write_text("x")


def test_t19t_panel24_members():
    expected = set(cdec.GROUP_A + cdec.GROUP_B) - {"INV", "CFW", "PAR"}
    assert set(cdec.PANEL24) == expected and len(cdec.PANEL24) == 24
    in_mask = {s: True for s in cdec.PRODUCT_IDS}
    members = cdec.total_members(list(cdec.PANEL), in_mask)
    assert members["total_af_panel24"] == list(cdec.PANEL24)


def test_t20t_rating_codes_are_missing_and_other_text_stops(tmp_path):
    day = pd.Timestamp("2000-01-01")
    for text in ("BRT", "ART", " BRT "):
        assert np.isnan(cdec.parse_value(text, "X", day))
    for text in ("brt", "BRTX", "ARF", "N/A"):
        with pytest.raises(cdec.StopCondition, match="non-numeric"):
            cdec.parse_value(text, "X", day)
    path = write_csv(
        tmp_path / "ANT.csv",
        [
            row("ANT", value="BRT"),
            row("ANT", day="20200102 0000", value="ART"),
            row("ANT", day="20200103 0000", value="ART"),
            row("ANT", day="20200104 0000"),
        ],
    )
    frame, info = cdec.load_station(path, "ANT")
    assert info["rating_codes"] == {"BRT": 1, "ART": 2} and info["missing_value_rows"] == 3
    assert info["rating_code_days"] == ["2020-01-01", "2020-01-02", "2020-01-03"]
    assert frame["value"].notna().sum() == 1
    with pytest.raises(cdec.StopCondition, match="UNITS"):
        cdec.load_station(write_csv(tmp_path / "ANT.csv", [row("ANT", value="BRT", units="CFS")]), "ANT")


def test_manifest_appends_only_declared_inputs(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "SHA.csv").write_text("a")
    manifest = tmp_path / "manifest.json"
    cdec.write_manifest(cdec.manifest_entries(raw), manifest)
    first = json.loads(manifest.read_text(encoding="utf-8"))
    (raw / "CHV.csv").write_text("b")
    assert cdec.write_manifest(cdec.manifest_entries(raw), manifest) is True
    both = json.loads(manifest.read_text(encoding="utf-8"))
    assert both[0] == first[0] and both[1]["access_dates"] == "2026-12-16 onward"
    assert cdec.write_manifest(cdec.manifest_entries(raw), manifest) is False
    (raw / "XXX.csv").write_text("c")
    with pytest.raises(cdec.StopCondition, match="XXX.csv"):
        cdec.write_manifest(cdec.manifest_entries(raw), manifest)


def test_ledger_append_is_idempotent(tmp_path):
    path = tmp_path / "ledger.md"
    path.write_text("| Date | Tier |\n|---|---|\n", encoding="utf-8")
    assert cdec.append_ledger(path) == 8
    first = path.read_bytes()
    assert cdec.append_ledger(path) == 0
    assert path.read_bytes() == first


real_files = pytest.mark.skipif(
    not all((cdec.RAW_DIR / f"{s}.csv").exists() for s in cdec.FILE_IDS), reason="raw CDEC files absent"
)


@pytest.fixture(scope="module")
def real_data():
    paths = cdec.check_file_set(cdec.RAW_DIR)
    for path in paths:
        cdec.check_header(path)
    cdec.date_guard(paths)
    raw, cleaned, step = {}, {}, {}
    for station, path in zip(cdec.FILE_IDS, paths):
        frame, _ = cdec.load_station(path, station)
        raw[station] = frame["value"].rename(station)
        cleaned[station], step[station], _, _ = cdec.clean_series(raw[station])
    return raw, cleaned, step


@real_files
def test_t13_real_extremes_survive_and_known_errors_removed(real_data):
    checks = cdec.known_value_checks(*real_data)
    assert [c for c in checks["A6"] if not c["ok"]] == []
    assert [c for c in checks["A7"] if not c["ok"]] == []


@real_files
def test_t14_september_1990_glitch_removed(real_data):
    checks = cdec.known_value_checks(*real_data)
    assert [c for c in checks["A8"] if not c["ok"]] == []
