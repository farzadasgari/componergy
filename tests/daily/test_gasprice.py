import pandas as pd

from componergy.daily.data import gasprice


def raw_frame():
    return pd.DataFrame(
        [
            ["Back to Contents", "Data 1: Henry Hub Natural Gas Spot Price"],
            ["Sourcekey", "RNGWHHD"],
            ["Date", "Henry Hub Natural Gas Spot Price (Dollars per Million Btu)"],
            [pd.Timestamp("2020-01-02"), 2.0],
            [None, None],
            [pd.Timestamp("2020-01-03"), 2.5],
            [pd.Timestamp("2020-01-07"), None],
            [pd.Timestamp("2020-01-13"), "3.0"],
        ]
    )


def test_clean_drops_header_and_blank_rows():
    out = gasprice.clean(raw_frame())
    assert list(out.columns) == ["date", "price_usd_mmbtu"]
    assert len(out) == 4
    assert pd.api.types.is_datetime64_any_dtype(out["date"])
    assert out["price_usd_mmbtu"].dtype == "float64"
    assert out["date"].is_monotonic_increasing
    assert out["price_usd_mmbtu"].tolist()[:2] == [2.0, 2.5]
    assert out["price_usd_mmbtu"].iloc[3] == 3.0


def test_clean_keeps_missing_prices_as_nan():
    out = gasprice.clean(raw_frame())
    assert out["price_usd_mmbtu"].isna().sum() == 1


def test_summarize_counts_gaps_longer_than_four_days():
    summary = gasprice.summarize(gasprice.clean(raw_frame()))
    assert summary["first_date"] == "2020-01-02"
    assert summary["last_date"] == "2020-01-13"
    assert summary["rows"] == 4
    assert summary["missing_values"] == 1
    assert summary["gaps_over_4_days"] == 1
