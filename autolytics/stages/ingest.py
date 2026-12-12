"""Load almost any tabular data source into a normalized pandas DataFrame."""
from __future__ import annotations

import csv
import io
import json
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..schemas import LoadInfo

ENCODINGS = ("utf-8-sig", "utf-8", "cp1252", "latin-1")
SUPPORTED = (
    ".csv .tsv .txt .dat .xlsx .xlsm .xls .json .jsonl .ndjson "
    ".parquet .feather .sqlite .sqlite3 .db .xml .html"
).split()

_CANDIDATE_DELIMITERS = (",", ";", "\t", "|")
_TIMESTAMP_LIKE = __import__("re").compile(r"\d{1,2}:\d{2}")


def _decode_bytes(raw_bytes: bytes, filename: str) -> tuple[str, str]:
    """Decode raw bytes cleanly, checking UTF-16/UTF-8 BOMs before single-byte fallbacks."""
    if not raw_bytes or not raw_bytes.strip():
        raise ValueError(f"File {filename!r} is empty.")

    if raw_bytes.startswith((b"\xff\xfe", b"\xfe\xff")) or b"\x00" in raw_bytes[:1024]:
        for enc in ("utf-16", "utf-16-le", "utf-16-be"):
            try:
                return raw_bytes.decode(enc), enc
            except UnicodeDecodeError:
                continue

    last_err: Exception | None = None
    for enc in ENCODINGS:
        try:
            return raw_bytes.decode(enc), enc
        except UnicodeDecodeError as e:
            last_err = e
    raise ValueError(f"Could not decode {filename!r}: {last_err}")


def _detect_delimiter(sample: str, ext: str) -> str:
    """Detect the most structurally consistent field delimiter from a text sample."""
    if ext == ".tsv":
        return "\t"

    lines = [ln for ln in sample.splitlines() if ln.strip()][:30]
    if not lines:
        return ","

    best_delim: str | None = None
    best_score = -1.0

    for delim in _CANDIDATE_DELIMITERS:
        try:
            rows = list(csv.reader(lines, delimiter=delim))
        except csv.Error:
            continue
        widths = [len(r) for r in rows if r]
        if not widths:
            continue
        counts = Counter(widths)
        modal_width, modal_freq = counts.most_common(1)[0]
        if modal_width <= 1:
            continue
        consistency = modal_freq / len(widths)
        if consistency >= 0.7:
            score = consistency * 100.0 + min(modal_width, 50)
            if score > best_score:
                best_score = score
                best_delim = delim

    if best_delim is not None:
        return best_delim

    try:
        sniffed = csv.Sniffer().sniff("\n".join(lines), delimiters=",;\t|").delimiter
        return sniffed
    except csv.Error:
        pass

    # Only fall back to ':' if lines cleanly split into >1 columns and don't look like HH:MM timestamps.
    if not any(_TIMESTAMP_LIKE.search(ln) for ln in lines[:10]):
        try:
            rows = list(csv.reader(lines, delimiter=":"))
            widths = [len(r) for r in rows if r]
            if widths and min(widths) > 1 and len(set(widths)) == 1:
                return ":"
        except csv.Error:
            pass

    return ","


def _read_text_table(path: Path) -> tuple[pd.DataFrame, LoadInfo]:
    info = LoadInfo(str(path), "delimited text")
    raw_bytes = path.read_bytes()
    raw, enc = _decode_bytes(raw_bytes, path.name)
    info.encoding = enc

    sample = raw[:32768]
    sep = _detect_delimiter(sample, path.suffix.lower())
    info.delimiter = sep

    bad_lines = 0

    def _collect_bad(_bad_line: list[str]) -> None:
        nonlocal bad_lines
        bad_lines += 1
        return None

    try:
        df = pd.read_csv(
            io.StringIO(raw),
            sep=sep,
            index_col=False,
            engine="python",
            skip_blank_lines=True,
            on_bad_lines=_collect_bad,
        )
    except pd.errors.EmptyDataError as e:
        raise ValueError(f"File {path.name!r} contains no tabular rows.") from e
    except Exception as e:
        raise ValueError(f"Could not parse delimited text in {path.name!r}: {e}") from e

    non_empty_lines = [ln for ln in sample.splitlines() if ln.strip()]
    if df.shape[1] == 1 and sep != "," and non_empty_lines and "," in non_empty_lines[0]:
        bad_lines = 0
        df = pd.read_csv(
            io.StringIO(raw),
            sep=",",
            index_col=False,
            engine="python",
            skip_blank_lines=True,
            on_bad_lines=_collect_bad,
        )
        info.delimiter = ","

    info.bad_lines_skipped = bad_lines
    if bad_lines:
        info.notes.append(f"Skipped {bad_lines} malformed row(s) whose column count did not match the header.")
    return df, info


def _flatten_json(obj: Any) -> pd.DataFrame:
    if isinstance(obj, list):
        if not obj:
            raise ValueError("JSON array is empty.")
        if all(isinstance(x, dict) for x in obj):
            return pd.json_normalize(obj)
        return pd.DataFrame({"value": obj})
    if isinstance(obj, dict):
        if not obj:
            raise ValueError("JSON object is empty.")
        for v in obj.values():
            if isinstance(v, list) and v and isinstance(v[0], dict):
                return pd.json_normalize(v)
        if all(isinstance(v, dict) for v in obj.values()):
            df = pd.DataFrame.from_dict(obj, orient="index")
            df.index.name = "record_key"
            return df.reset_index()
        try:
            return pd.DataFrame(obj)
        except ValueError:
            return pd.json_normalize(obj)
    raise ValueError("JSON must be a list of records or an object containing tabular records.")


def _read_json_file(path: Path) -> tuple[pd.DataFrame, LoadInfo]:
    info = LoadInfo(str(path), "json")
    raw, enc = _decode_bytes(path.read_bytes(), path.name)
    info.encoding = enc
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON in {path.name!r}: {e}") from e
    return _flatten_json(obj), info


def _read_sqlite(path: Path, table: str | int | None) -> tuple[pd.DataFrame, LoadInfo]:
    info = LoadInfo(str(path), "sqlite")
    with sqlite3.connect(path) as con:
        tables = [
            r[0]
            for r in con.execute(
                "SELECT name FROM sqlite_master WHERE type IN ('table','view') "
                "AND name NOT LIKE 'sqlite_%'"
            )
        ]
        if not tables:
            raise ValueError("SQLite database contains no tables.")
        if isinstance(table, int):
            if not 0 <= table < len(tables):
                raise ValueError(f"Table index {table} out of range (found {len(tables)} table(s): {tables}).")
            name = tables[table]
        else:
            name = table or tables[0]
        if name not in tables:
            raise ValueError(f"Table {name!r} not found. Available: {tables}")
        escaped = name.replace('"', '""')
        df = pd.read_sql_query(f'SELECT * FROM "{escaped}"', con)
    info.sheet = name
    if len(tables) > 1:
        info.notes.append(f"Database has {len(tables)} tables; used {name!r}. Others: {tables}")
    return df, info


def _promote_excel_header(df: pd.DataFrame, info: LoadInfo) -> pd.DataFrame:
    """Detect and promote a real header row when an Excel sheet starts with title/blank banner rows."""
    if df.empty or df.shape[1] < 2:
        return df
    unnamed_ratio = sum(str(c).startswith("Unnamed:") for c in df.columns) / len(df.columns)
    if unnamed_ratio < 0.5:
        return df

    for idx in range(min(8, len(df))):
        row = df.iloc[idx]
        non_null = row.dropna()
        if len(non_null) < max(2, int(df.shape[1] * 0.5)):
            continue
        as_str = [str(v).strip() for v in non_null]
        if all(s and not s.replace(".", "", 1).isdigit() for s in as_str) and len(set(as_str)) == len(as_str):
            new_cols = [
                str(v).strip() if pd.notna(v) and str(v).strip() else f"unnamed_{i}"
                for i, v in enumerate(row.tolist())
            ]
            promoted = df.iloc[idx + 1 :].copy().reset_index(drop=True)
            promoted.columns = new_cols
            info.notes.append(f"Detected banner row(s) in Excel sheet; promoted row {idx + 2} as table headers.")
            return promoted
    return df


def _read_excel(path: Path, sheet: str | int | None) -> tuple[pd.DataFrame, LoadInfo]:
    info = LoadInfo(str(path), "excel")
    try:
        xl = pd.ExcelFile(path)
    except ImportError as e:
        if path.suffix.lower() == ".xls":
            raise ValueError(
                "Reading legacy .xls files requires 'xlrd'. Install with: pip install 'autolytics[legacy]'"
            ) from e
        raise ValueError(f"Could not open Excel file {path.name!r}: {e}") from e
    except Exception as e:
        raise ValueError(f"Could not read Excel file {path.name!r}: {e}") from e

    with pd.ExcelFile(path) as xl:
        names = xl.sheet_names
    if not names:
        raise ValueError(f"Excel workbook {path.name!r} contains no sheets.")
    if isinstance(sheet, int):
        if not 0 <= sheet < len(names):
            raise ValueError(f"Sheet index {sheet} out of range (available: {names}).")
        chosen = names[sheet]
    else:
        chosen = sheet or names[0]
        if chosen not in names:
            raise ValueError(f"Sheet {chosen!r} not found. Available: {names}")
    df = pd.read_excel(path, sheet_name=chosen)
    df = _promote_excel_header(df, info)
    info.sheet = str(chosen)
    if len(names) > 1:
        info.notes.append(f"Workbook has {len(names)} sheets; used {chosen!r}. Others: {names}")
    return df, info


def _normalise_frame_structure(df: pd.DataFrame) -> pd.DataFrame:
    """Flatten MultiIndex columns, stringify headers, drop empty whitespace/NaN rows & columns."""
    df = df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        flat = []
        for tup in df.columns:
            parts = [str(x).strip() for x in tup if pd.notna(x) and str(x).strip() and not str(x).startswith("Unnamed:")]
            flat.append("_".join(parts) if parts else "column")
        df.columns = flat
    else:
        df.columns = [str(c) if pd.notna(c) and str(c).strip() else "column" for c in df.columns]

    # Convert blank strings to NaN only for checking fully-empty rows/columns without altering real values.
    is_blank_col = []
    for i in range(df.shape[1]):
        col = df.iloc[:, i]
        if col.isna().all():
            is_blank_col.append(True)
        elif col.dtype == object or pd.api.types.is_string_dtype(col):
            nn = col.dropna()
            is_blank_col.append(bool(nn.map(lambda v: isinstance(v, str) and not v.strip()).all()))
        else:
            is_blank_col.append(False)

    if any(is_blank_col):
        keep_idx = [i for i, b in enumerate(is_blank_col) if not b]
        df = df.iloc[:, keep_idx]

    df = df.dropna(how="all").reset_index(drop=True)
    return df


def load_data(source: Any, sheet: str | int | None = None) -> tuple[pd.DataFrame, LoadInfo]:
    """Load a file path or an in-memory DataFrame. Returns (DataFrame, LoadInfo)."""
    if isinstance(source, pd.DataFrame):
        df = _normalise_frame_structure(source)
        if df.empty or df.shape[1] == 0:
            raise ValueError("Input DataFrame contains no data rows or columns.")
        info = LoadInfo(
            "<DataFrame>",
            "dataframe",
            rows_loaded=len(df),
            columns_loaded=df.shape[1],
        )
        return df, info

    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"No such file: {path}")
    if path.stat().st_size == 0:
        raise ValueError(f"File {path.name!r} is empty (0 bytes).")
    ext = path.suffix.lower()

    if ext in {".csv", ".tsv", ".txt", ".dat"}:
        df, info = _read_text_table(path)
    elif ext in {".xlsx", ".xlsm", ".xls"}:
        df, info = _read_excel(path, sheet)
    elif ext == ".json":
        df, info = _read_json_file(path)
    elif ext in {".jsonl", ".ndjson"}:
        info = LoadInfo(str(path), "json lines")
        raw, enc = _decode_bytes(path.read_bytes(), path.name)
        info.encoding = enc
        df = pd.read_json(io.StringIO(raw), lines=True)
    elif ext == ".parquet":
        info = LoadInfo(str(path), "parquet")
        df = pd.read_parquet(path)
    elif ext == ".feather":
        info = LoadInfo(str(path), "feather")
        df = pd.read_feather(path)
    elif ext in {".sqlite", ".sqlite3", ".db"}:
        df, info = _read_sqlite(path, sheet)
    elif ext == ".xml":
        info = LoadInfo(str(path), "xml")
        df = pd.read_xml(path)
    elif ext == ".html":
        info = LoadInfo(str(path), "html table")
        tables = pd.read_html(path)
        if not tables:
            raise ValueError(f"No HTML tables found in {path.name!r}.")
        df = tables[0]
        if len(tables) > 1:
            info.notes.append(f"Page has {len(tables)} tables; used the first.")
    else:
        try:
            df, info = _read_text_table(path)
            info.notes.append(f"Unrecognised extension {ext!r}; parsed as delimited text.")
        except Exception as e:
            raise ValueError(
                f"Unsupported file type {ext!r}. Supported: {', '.join(SUPPORTED)}"
            ) from e

    df = _normalise_frame_structure(df)
    if df.empty or df.shape[1] == 0:
        raise ValueError("The file loaded but contains no data rows.")
    info.rows_loaded = len(df)
    info.columns_loaded = df.shape[1]
    return df, info
