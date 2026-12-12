import json
import sqlite3

import pandas as pd
import pytest

from autolytics.stages.ingest import load_data


def test_utf16_csv_decoded(tmp_path):
    p = tmp_path / "utf16.csv"
    content = "name,score\nAlice,91\nBob,84\n"
    p.write_bytes(content.encode("utf-16"))
    df, info = load_data(p)
    assert list(df.columns) == ["name", "score"]
    assert len(df) == 2
    assert "utf-16" in (info.encoding or "").lower()


def test_timestamps_not_split_on_colon(tmp_path):
    p = tmp_path / "ts.csv"
    p.write_text("event_time,value\n2025-01-01 12:30:45,10\n2025-01-02 14:05:00,20\n", encoding="utf-8")
    df, info = load_data(p)
    assert list(df.columns) == ["event_time", "value"]
    assert info.delimiter == ","
    assert len(df) == 2


def test_malformed_csv_lines_tracked(tmp_path):
    p = tmp_path / "bad_rows.csv"
    p.write_text("a,b\n1,2\n3,4,5,6\n7,8\n", encoding="utf-8")
    df, info = load_data(p)
    assert len(df) == 2
    assert info.bad_lines_skipped == 1
    assert any("malformed" in n.lower() for n in info.notes)


def test_empty_file_raises(tmp_path):
    p = tmp_path / "empty.csv"
    p.write_text("", encoding="utf-8")
    with pytest.raises(ValueError):
        load_data(p)


def test_json_dict_of_dicts(tmp_path):
    p = tmp_path / "records.json"
    p.write_text(json.dumps({"r1": {"x": 1, "y": "a"}, "r2": {"x": 2, "y": "b"}}), encoding="utf-8")
    df, info = load_data(p)
    assert len(df) == 2
    assert set(["record_key", "x", "y"]) <= set(df.columns)


def test_excel_banner_rows_promoted(tmp_path):
    p = tmp_path / "banner.xlsx"
    raw = pd.DataFrame([
        ["Quarterly Report", None, None],
        [None, None, None],
        ["Region", "Units", "Revenue"],
        ["North", 10, 500],
        ["South", 20, 900],
    ])
    raw.to_excel(p, index=False, header=False)
    df, info = load_data(p)
    assert list(df.columns) == ["Region", "Units", "Revenue"]
    assert len(df) == 2
    assert any("banner" in n.lower() for n in info.notes)


def test_multiindex_dataframe_flattened():
    cols = pd.MultiIndex.from_tuples([("Sales", "Q1"), ("Sales", "Q2")])
    df_in = pd.DataFrame([[10, 20], [30, 40]], columns=cols)
    df, _ = load_data(df_in)
    assert list(df.columns) == ["Sales_Q1", "Sales_Q2"]


def test_sqlite_escaped_table_name(tmp_path):
    p = tmp_path / "data.sqlite"
    df_in = pd.DataFrame({"x": [1, 2, 3], "y": [4, 5, 6]})
    with sqlite3.connect(p) as con:
        df_in.to_sql('my "table"', con, index=False)
    df, info = load_data(p)
    assert len(df) == 3
    assert info.sheet == 'my "table"'
