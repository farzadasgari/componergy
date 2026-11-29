import pytest

from componergy.daily.data import wsihist

PRIMARY_HEADER = " WY  Oct-Mar Apr-Jul   WYsum   Index Yr-type Oct-Mar Apr-Jul   WYsum  Index Yr-type"
SECONDARY_HEADER = " WY            Index Yr-type                   Index Yr-type"
PRIMARY_ENDS = [12, 20, 28, 36, 42, 52, 60, 68, 75, 81]
SECONDARY_ENDS = [20, 28, 52, 60]


def line(wy, values, ends):
    chars = list(str(wy).ljust(90))
    for token, end in zip(values, ends):
        if token is None:
            continue
        token = str(token)
        chars[end - len(token) : end] = token
    return "".join(chars).rstrip() + "  "


def make_page():
    rows = [
        line(1905, [None] * 5 + [1.82, 3.36, 5.30, 3.24, "AN"], PRIMARY_ENDS),
        line(1906, [12.57, 12.92, 26.71, 11.76, "W", 2.53, 9.24, 12.43, 6.70, "W"], PRIMARY_ENDS),
        line(2025, [14.04, 5.57, 20.43, 8.98, "AN", 1.43, 2.61, 4.17, 2.55, "BN"], PRIMARY_ENDS),
    ]
    secondary = [
        line(2024, [8.4, "AN", 3.4, "AN"], SECONDARY_ENDS),
        line(2025, [9.1, "AN", 2.6, "BN"], SECONDARY_ENDS),
    ]
    body = "\r\n".join(
        [
            "Department of Water Resources",
            "",
            "     [..........Sacramento Valley..........] [.........San Joaquin Valley..........]",
            PRIMARY_HEADER,
            "-" * 84,
            *rows,
            "",
            "min     2.49    1.77    5.12    3.11            0.22    0.74    1.05   0.81        ",
            "",
            "      Eight River Runoff [maf]",
            " WY      Dec     Jan     Feb     Mar     Apr     May",
            "2024    0.96    2.32    3.92    3.89    3.86    3.87",
            "",
            "Official Year Classifications based on May 1 Runoff Forecasts",
            "     Sacramento Valley Index        San Joaquin Valley Index",
            SECONDARY_HEADER,
            *secondary,
            "",
            "Abbreviations:",
        ]
    )
    return f"<html><body><pre>\r\n{body}\r\n</pre></body></html>"


def test_parse_primary_rows():
    df = wsihist.parse_primary(make_page())
    assert list(df.columns) == wsihist.PRIMARY_COLUMNS
    assert df["wy"].tolist() == [1905, 1906, 2025]
    first = df.iloc[0]
    assert first[["sac_oct_mar", "sac_apr_jul", "sac_wysum", "sac_index"]].isna().all()
    assert first["sac_type"] != first["sac_type"]
    assert first["sj_oct_mar"] == pytest.approx(1.82)
    assert first["sj_index"] == pytest.approx(3.24)
    assert first["sj_type"] == "AN"
    last = df.iloc[2]
    assert last["sac_oct_mar"] == pytest.approx(14.04)
    assert last["sac_index"] == pytest.approx(8.98)
    assert last["sac_type"] == "AN"
    assert last["sj_wysum"] == pytest.approx(4.17)
    assert last["sj_type"] == "BN"


def test_parse_secondary_rows():
    df = wsihist.parse_secondary(make_page())
    assert list(df.columns) == wsihist.SECONDARY_COLUMNS
    assert df["wy"].tolist() == [2024, 2025]
    assert df["sac_index"].tolist() == [8.4, 9.1]
    assert df["sac_type"].tolist() == ["AN", "AN"]
    assert df["sj_index"].tolist() == [3.4, 2.6]
    assert df["sj_type"].tolist() == ["AN", "BN"]


def test_compare_tables():
    page = make_page()
    result = wsihist.compare_tables(
        wsihist.parse_primary(page), wsihist.parse_secondary(page), start=2025, end=2025
    )
    assert result["years"] == 1
    assert result["max_abs_sac_index_diff"] == pytest.approx(0.12)
    assert result["sac_type_mismatches"] == 0
    assert result["sj_type_mismatches"] == 0


def test_missing_secondary_returns_none():
    page = make_page().split("Official Year Classifications")[0] + "</pre>"
    assert wsihist.parse_secondary(page) is None


def test_unknown_year_type_raises():
    page = make_page().replace("BN", "XX")
    with pytest.raises(wsihist.WsihistParseError):
        wsihist.parse_primary(page)


def test_no_preformatted_block_raises():
    with pytest.raises(wsihist.WsihistParseError):
        wsihist.parse_primary("<html></html>")
