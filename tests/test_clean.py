import numpy as np
import pandas as pd

from autolytics import Config, clean, validate_data


def test_signed_currency_and_decimal_comma():
    df = pd.DataFrame({
        "us_price": ["-$1,200.50", "-MK 2,300", "USD 450", "(100.00)", "$1,500"],
        "eu_weight": ["1.234,50", "45,25", "12,5", "100,00", "0,75"],
        "code": ["0012", "0045", "0099", "0102", "0550"],
    })
    res = clean(df)
    assert res.schema["us_price"] == "numeric"
    assert res.df["us_price"].iloc[0] == -1200.50
    assert res.df["us_price"].iloc[1] == -2300.0
    assert res.df["us_price"].iloc[3] == -100.0
    assert res.schema["eu_weight"] == "numeric"
    assert res.df["eu_weight"].iloc[0] == 1234.50
    assert res.df["eu_weight"].iloc[1] == 45.25
    assert res.schema["code"] != "numeric"  # leading zeros preserved


def test_infinities_and_nested_json_handled():
    df = pd.DataFrame({
        "val": [1.0, 2.0, np.inf, -np.inf, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
        "meta": [{"a": 1}, ["x", "y"], {"b": 2}, ["z"], {"a": 1}, {"c": 3}, ["x"], {"d": 4}, {"e": 5}, {"f": 6}],
    })
    res = clean(df)
    assert np.isfinite(res.df["val"]).all()
    assert res.imputed_rows["val"] == [2, 3]
    assert any("infinite" in e["action"].lower() for e in res.log)
    assert any("serialised" in e["action"].lower() for e in res.log)


def test_sorted_numeric_not_classified_as_id():
    df = pd.DataFrame({
        "year": [2015, 2016, 2018, 2019, 2020, 2022, 2024, 2025],
        "row_idx": list(range(1, 9)),
        "revenue": [100.0, 120.0, 150.0, 160.0, 180.0, 210.0, 240.0, 260.0],
    })
    res = clean(df)
    assert res.schema["year"] == "numeric"
    assert res.schema["row_idx"] == "id"
    assert res.schema["revenue"] == "numeric"


def test_timezone_aware_dates_normalized():
    df = pd.DataFrame({
        "ts": ["2025-01-01T10:00:00Z", "2025-01-02T12:00:00+02:00", "2025-01-03T08:00:00Z",
               "2025-01-04T09:00:00Z", "2025-01-05T11:00:00Z", "2025-01-06T12:00:00Z"],
        "v": [1, 2, 3, 4, 5, 6],
    })
    res = clean(df)
    assert res.schema["ts"] == "datetime"
    assert res.df["ts"].dt.tz is None


def test_nullable_extension_dtypes_and_validation():
    df = pd.DataFrame({
        "num": pd.Series([1, 2, pd.NA, 4, 5, 6, 7, 8, 9, 10], dtype="Int64"),
        "flag": pd.Series([True, False, pd.NA, True, False, True, False, True, False, True], dtype="boolean"),
        "grp": pd.Series(["a", "b", "a", "b", "a", "b", "a", "b", "a", "b"], dtype="string"),
    })
    res = clean(df, Config(numeric_impute="none"))
    assert res.schema["num"] == "numeric"
    assert res.schema["flag"] == "boolean"
    val = validate_data(res)
    assert 0 <= val.score <= 100
