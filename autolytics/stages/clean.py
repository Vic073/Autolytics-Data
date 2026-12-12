"""Rule-driven, deterministic, fully logged data cleaning and type inference."""
from __future__ import annotations

import json
import re
import warnings

import numpy as np
import pandas as pd

from ..config import Config
from ..schemas import (
    BOOLEAN,
    CATEGORICAL,
    CONSTANT,
    DATETIME,
    ID,
    NUMERIC,
    TEXT,
    CleanResult,
)

NA_TOKENS = {
    "", "na", "n/a", "n.a.", "nan", "null", "none", "nil", "missing", "unknown",
    "undefined", "-", "--", "?", "#n/a", "#na", "not available", "not recorded", "inf", "-inf",
}
TRUE_TOKENS = {"yes", "y", "true", "t", "positive", "pos"}
FALSE_TOKENS = {"no", "n", "false", "f", "negative", "neg"}
ID_NAME = re.compile(r"(^|_)(id|uuid|guid|index|idx|no|number|code|ref|key)$")

_CURRENCY_PREFIX = re.compile(
    r"^\s*([+-]?)\s*(?:MWK|MK|KES|KSh|USD|ZAR|EUR|GBP|NGN|GHS|TZS|UGX|INR|CHF|CAD|AUD|[$£€¥₹₦R])\s*([+-]?)",
    re.IGNORECASE,
)
_UNIT_SUFFIX = re.compile(r"^(-?\(?[\d.,]+)\s*([A-Za-z%/°]{1,6}(?:/[A-Za-z]{1,4})?)\)?$")
_EU_THOUSANDS_COMMA_DEC = re.compile(r"^[+-]?\d{1,3}(\.\d{3})+,\d{1,4}$")
_PLAIN_COMMA_DEC = re.compile(r"^[+-]?\d+,\d{1,2}$")
_US_THOUSANDS = re.compile(r"^[+-]?\d{1,3}(,\d{3})+(\.\d+)?$")
_DAY_FIRST = re.compile(r"^\s*(\d{1,2})[/.-](\d{1,2})[/.-](\d{2,4})\s*$")
_VERSION_OR_IP = re.compile(r"^\s*\d+\.\d+\.\d+(?:\.\d+)?\s*$")
_PURE_FLOAT = re.compile(r"^\s*[+-]?\d+(?:\.\d+)?\s*$")


def _snake(name: str) -> str:
    s = re.sub(r"[^0-9a-zA-Z]+", "_", str(name).strip())
    s = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", s)
    s = s.strip("_").lower()
    return s or "column"


def _standardize_columns(df: pd.DataFrame, res: CleanResult) -> pd.DataFrame:
    new, seen = [], {}
    for old in df.columns:
        base = _snake(old)
        if base.startswith("unnamed"):
            base = "unnamed"
        n = seen.get(base, 0)
        seen[base] = n + 1
        name = base if n == 0 else f"{base}_{n + 1}"
        new.append(name)
        if name != str(old):
            res.renamed[str(old)] = name
    changed = len(res.renamed)
    df.columns = new
    if changed:
        res.add("columns", f"Standardised {changed} column name(s) to snake_case", count=changed)
    return df


def _flatten_unhashable_and_ext_dtypes(df: pd.DataFrame, res: CleanResult) -> pd.DataFrame:
    """Normalise nested dicts/lists and pandas nullable extension dtypes so downstream tools never fail."""
    for col in df.columns:
        s = df[col]
        if isinstance(s.dtype, pd.CategoricalDtype):
            df[col] = s.astype("object")
        elif isinstance(s.dtype, (pd.Int8Dtype, pd.Int16Dtype, pd.Int32Dtype, pd.Int64Dtype,
                                pd.UInt8Dtype, pd.UInt16Dtype, pd.UInt32Dtype, pd.UInt64Dtype,
                                pd.Float32Dtype, pd.Float64Dtype)):
            df[col] = s.astype("float64") if s.isna().any() else s.to_numpy()
        elif isinstance(s.dtype, pd.BooleanDtype):
            df[col] = s.map(lambda v: np.nan if pd.isna(v) else bool(v)).astype("object")
        elif pd.api.types.is_string_dtype(s) and s.dtype != object:
            df[col] = s.map(lambda v: np.nan if pd.isna(v) else str(v)).astype("object")

        if df[col].dtype == object:
            has_nested = df[col].map(lambda v: isinstance(v, (list, dict, tuple, set))).any()
            if has_nested:
                count = int(df[col].map(lambda v: isinstance(v, (list, dict, tuple, set))).sum())

                def _ser(v):
                    if isinstance(v, (list, dict)):
                        return json.dumps(v, ensure_ascii=False, sort_keys=True)
                    if isinstance(v, (tuple, set)):
                        return ", ".join(map(str, v))
                    return v

                df[col] = df[col].map(_ser)
                res.add("types", "Serialised nested list/dict values to text", col, count)
    return df


def _normalise_strings(df: pd.DataFrame, res: CleanResult) -> pd.DataFrame:
    for col in df.columns:
        if df[col].dtype == object or pd.api.types.is_string_dtype(df[col]):
            s = df[col].astype("object")
            was_na = int(s.isna().sum())
            stripped = s.map(lambda v: re.sub(r"\s+", " ", v).strip() if isinstance(v, str) else v)
            trimmed = int(((stripped != s) & s.notna()).sum())
            is_na_token = stripped.map(lambda v: isinstance(v, str) and v.lower() in NA_TOKENS)
            stripped = stripped.mask(is_na_token, np.nan)
            df[col] = stripped
            if trimmed:
                res.add("strings", "Trimmed/collapsed whitespace", col, trimmed)
            new_na = int(df[col].isna().sum() - was_na)
            if new_na > 0:
                res.add("missing", "Converted placeholder text (N/A, null, -, ...) to missing", col, new_na)
    return df


def _replace_infinities(df: pd.DataFrame, res: CleanResult) -> pd.DataFrame:
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_bool_dtype(df[col]):
            arr = pd.to_numeric(df[col], errors="coerce")
            inf_mask = np.isinf(arr.to_numpy(dtype="float64", na_value=np.nan))
            n_inf = int(inf_mask.sum())
            if n_inf:
                df[col] = arr.mask(inf_mask, np.nan)
                res.add("missing", "Replaced infinite values (±inf) with missing", col, n_inf)
    return df


def _uses_decimal_comma(strs: pd.Series) -> bool:
    """Detect European decimal comma formatting at column level without breaking US thousands."""
    sample = strs.str.strip()
    if sample.map(lambda v: bool(_US_THOUSANDS.match(v))).any():
        return False
    eu_hits = int(sample.map(lambda v: bool(_EU_THOUSANDS_COMMA_DEC.match(v) or _PLAIN_COMMA_DEC.match(v))).sum())
    return eu_hits > 0 and eu_hits >= max(1, int(0.1 * len(sample)))


def _try_numeric(s: pd.Series) -> tuple[pd.Series | None, str, int]:
    nn = s.dropna()
    if nn.empty:
        return None, "", 0
    strs = nn.astype(str)
    if strs.str.match(r"^0\d+$").mean() > 0.5:
        return None, "", 0

    decimal_comma = _uses_decimal_comma(strs)
    units: set[str] = set()

    def conv(v: str):
        v = v.strip()
        neg = v.startswith("(") and v.endswith(")")
        v = v.strip("()").strip()

        m_cur = _CURRENCY_PREFIX.match(v)
        if m_cur:
            sign = m_cur.group(1) or m_cur.group(2)
            v = sign + v[m_cur.end() :].strip()

        m_unit = _UNIT_SUFFIX.match(v)
        if m_unit and not re.fullmatch(r"[\d.,]+", v):
            units.add(m_unit.group(2).lower())
            v = m_unit.group(1)

        v = re.sub(r"[\s$£€¥₹₦%]", "", v)
        if decimal_comma:
            v = v.replace(".", "").replace(",", ".")
        else:
            v = v.replace(",", "")

        try:
            x = float(v)
        except ValueError:
            return np.nan
        if np.isinf(x):
            return np.nan
        return -x if neg else x

    parsed = s.map(lambda v: conv(v) if isinstance(v, str) else v)
    parsed = pd.to_numeric(parsed, errors="coerce")
    parsed = parsed.mask(np.isinf(parsed.to_numpy(dtype="float64", na_value=np.nan)), np.nan)

    valid_count = int(parsed.notna().sum())
    ratio = valid_count / len(nn)
    if len(units) > 2:
        return None, "", 0
    if ratio >= 0.9:
        lost = int(len(nn) - valid_count)
        note = "Parsed text as numbers (stripped separators/currency/%/units)"
        if decimal_comma:
            note += " [decimal comma]"
        if units:
            note += f" [units seen: {', '.join(sorted(units))}]"
        if lost:
            note += f"; {lost} unparseable value(s) set to missing"
        return parsed, note, lost
    return None, "", 0


def _looks_day_first(strs: pd.Series) -> bool:
    """True when slash/dash dates only make sense as dd/mm (some first part > 12, no second part > 12)."""
    firsts, seconds = [], []
    for v in strs:
        m = _DAY_FIRST.match(v)
        if m:
            firsts.append(int(m.group(1)))
            seconds.append(int(m.group(2)))
    return bool(firsts) and max(firsts) > 12 and max(seconds) <= 12


def _try_datetime(s: pd.Series, min_ratio: float) -> tuple[pd.Series | None, int]:
    nn = s.dropna().astype(str)
    if nn.empty:
        return None, 0
    if not nn.str.contains(r"\d").mean() > 0.9:
        return None, 0
    if not nn.str.contains(r"[-/.:]|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)", case=False).mean() > 0.9:
        return None, 0
    if nn.str.match(_VERSION_OR_IP).mean() > 0.5 or nn.str.match(_PURE_FLOAT).mean() > 0.5:
        return None, 0

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dayfirst = _looks_day_first(nn)
        parsed = None
        try:
            parsed = pd.to_datetime(s, errors="coerce", format="mixed", dayfirst=dayfirst)
        except (TypeError, ValueError):
            try:
                parsed = pd.to_datetime(s, errors="coerce", dayfirst=dayfirst)
            except (TypeError, ValueError):
                parsed = None

        # Retry with utc=True if mixed timezones prevented direct conversion.
        if parsed is None or parsed.dtype == object:
            try:
                parsed = pd.to_datetime(s, errors="coerce", format="mixed", utc=True)
            except (TypeError, ValueError):
                try:
                    parsed = pd.to_datetime(s, errors="coerce", utc=True)
                except (TypeError, ValueError):
                    return None, 0

    if pd.api.types.is_datetime64_any_dtype(parsed) and getattr(parsed.dt, "tz", None) is not None:
        parsed = parsed.dt.tz_convert("UTC").dt.tz_localize(None)

    valid_count = int(parsed.notna().sum())
    if valid_count / len(nn) >= min_ratio:
        lost = int(len(nn) - valid_count)
        return parsed, lost
    return None, 0


def _try_boolean(s: pd.Series) -> pd.Series | None:
    nn = s.dropna()
    if nn.empty or nn.nunique() > 2:
        return None
    toks = {str(v).strip().lower() for v in nn.unique()}
    if toks <= (TRUE_TOKENS | FALSE_TOKENS):
        return s.map(lambda v: np.nan if pd.isna(v) else str(v).strip().lower() in TRUE_TOKENS)
    return None


def _infer_types(df: pd.DataFrame, cfg: Config, res: CleanResult) -> pd.DataFrame:
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_bool_dtype(s):
            df[col] = s.astype("object")
            continue
        if pd.api.types.is_datetime64_any_dtype(s):
            if getattr(s.dt, "tz", None) is not None:
                df[col] = s.dt.tz_convert("UTC").dt.tz_localize(None)
            continue
        if pd.api.types.is_numeric_dtype(s):
            continue

        b = _try_boolean(s)
        if b is not None:
            df[col] = b.astype("object")
            res.add("types", "Converted yes/no style text to boolean", col, int(s.notna().sum()))
            continue

        n, note, lost = _try_numeric(s)
        if n is not None:
            df[col] = n
            if lost:
                res.coerced_missing[col] = lost
            res.add("types", note, col, int(s.notna().sum()))
            continue

        d, lost_dt = _try_datetime(s, cfg.datetime_min_parse_ratio)
        if d is not None:
            df[col] = d
            if lost_dt:
                res.coerced_missing[col] = lost_dt
            res.add("types", "Parsed text as dates", col, int(d.notna().sum()))
    return df


def _normalise_case(df: pd.DataFrame, res: CleanResult) -> pd.DataFrame:
    """Merge category spellings that differ only by case ('male', 'MALE', 'Male' -> the most common form)."""
    for col in df.columns:
        s = df[col]
        if not (s.dtype == object or pd.api.types.is_string_dtype(s)):
            continue
        vals = s.dropna()
        if vals.empty or not vals.map(lambda v: isinstance(v, str)).all():
            continue
        if vals.nunique() > 60 or vals.nunique() / len(vals) > 0.5:
            continue
        counts = vals.value_counts()
        canon: dict[str, str] = {}
        for k in counts.index:
            canon.setdefault(k.casefold(), k)
        mapped = s.map(lambda v: canon.get(v.casefold(), v) if isinstance(v, str) else v)
        changed = int(((mapped != s) & s.notna()).sum())
        if changed:
            df[col] = mapped
            res.add("categories", "Merged spellings that differed only by letter case", col, changed)
    return df


def _is_sequential_index(nn: pd.Series) -> bool:
    if len(nn) <= 5:
        return False
    diffs = nn.diff().dropna()
    return bool((diffs == 1).all() and nn.iloc[0] in (0, 1))


def _classify(s: pd.Series, name: str, cfg: Config) -> str:
    nn = s.dropna()
    n, u = len(nn), nn.nunique()
    if n == 0 or u <= 1:
        return CONSTANT
    if pd.api.types.is_datetime64_any_dtype(s):
        return DATETIME
    if pd.api.types.is_bool_dtype(s) or set(map(str, nn.unique())) <= {"True", "False"}:
        return BOOLEAN
    if pd.api.types.is_numeric_dtype(s):
        integer_like = bool((nn % 1 == 0).all())
        if integer_like and u == n and n > 1 and (ID_NAME.search(name) or _is_sequential_index(nn)):
            return ID
        if integer_like and u <= min(cfg.category_max_unique, 10) and u < n and (u / n) <= 0.5:
            return CATEGORICAL
        return NUMERIC
    avg_len = nn.astype(str).str.len().mean()
    if n > 20 and u / n >= cfg.id_unique_ratio:
        return TEXT if avg_len > 40 else ID
    if avg_len > 60 and u / n > 0.5:
        return TEXT
    return CATEGORICAL


def _flag_outliers(df: pd.DataFrame, schema: dict[str, str], cfg: Config, res: CleanResult) -> None:
    if cfg.outlier_method == "none":
        return
    for col, kind in schema.items():
        if kind != NUMERIC:
            continue
        s = df[col].dropna()
        if len(s) < 8:
            continue
        if cfg.outlier_method == "zscore":
            sd = s.std()
            if not sd or np.isnan(sd):
                continue
            z = (df[col] - s.mean()) / sd
            mask = z.abs() > cfg.outlier_z
            lo, hi = s.mean() - cfg.outlier_z * sd, s.mean() + cfg.outlier_z * sd
        else:
            q1, q3 = s.quantile(0.25), s.quantile(0.75)
            iqr = q3 - q1
            if iqr == 0 or np.isnan(iqr):
                continue
            lo, hi = q1 - cfg.outlier_iqr_k * iqr, q3 + cfg.outlier_iqr_k * iqr
            mask = (df[col] < lo) | (df[col] > hi)
        count = int(mask.sum())
        if count:
            res.outliers[col] = {
                "count": count,
                "lower": float(lo),
                "upper": float(hi),
                "rows": [int(i) for i in df.index[mask]][:200],
            }
            if cfg.clip_outliers:
                df[col] = df[col].clip(lo, hi)
                res.add("outliers", f"Clipped to [{lo:.4g}, {hi:.4g}]", col, count)
            else:
                res.add("outliers", f"Flagged outside [{lo:.4g}, {hi:.4g}] (values kept)", col, count)


def _impute(df: pd.DataFrame, schema: dict[str, str], cfg: Config, res: CleanResult) -> None:
    for col, kind in schema.items():
        na_mask = df[col].isna()
        miss = int(na_mask.sum())
        if not miss:
            continue
        if kind == NUMERIC and cfg.numeric_impute != "none":
            fill = df[col].median() if cfg.numeric_impute == "median" else df[col].mean()
            if pd.isna(fill):
                continue
            res.imputed_rows[col] = [int(i) for i in df.index[na_mask]]
            df[col] = df[col].fillna(fill)
            res.add("missing", f"Filled with {cfg.numeric_impute} ({fill:.4g})", col, miss)
        elif kind in (CATEGORICAL, BOOLEAN, TEXT) and cfg.categorical_impute != "none":
            if kind == BOOLEAN:
                continue  # never invent a yes/no; leave as missing
            if cfg.categorical_impute == "mode" and not df[col].mode().empty:
                fill = df[col].mode().iloc[0]
            else:
                fill = "Unknown" if cfg.categorical_impute == "mode" else cfg.categorical_impute
            if pd.api.types.is_numeric_dtype(df[col]):
                fill = df[col].mode().iloc[0] if not df[col].mode().empty else 0
            if pd.isna(fill):
                continue
            res.imputed_rows[col] = [int(i) for i in df.index[na_mask]]
            df[col] = df[col].fillna(fill)
            res.add("missing", f"Filled with {fill!r}", col, miss)
        elif kind == DATETIME:
            res.add("missing", "Left missing dates untouched (not safe to guess)", col, miss)


def clean(df: pd.DataFrame, cfg: Config | None = None) -> CleanResult:
    cfg = cfg or Config()
    df = df.copy()
    res = CleanResult(df=df, schema={}, rows_in=len(df))

    df = _standardize_columns(df, res)
    df = _flatten_unhashable_and_ext_dtypes(df, res)
    df = _normalise_strings(df, res)
    df = _infer_types(df, cfg, res)
    df = _replace_infinities(df, res)
    df = _normalise_case(df, res)
    res.missing_before = {c: int(df[c].isna().sum()) for c in df.columns}

    if cfg.drop_duplicates:
        dup = int(df.duplicated().sum())
        if dup:
            df = df.drop_duplicates().reset_index(drop=True)
            res.add("rows", "Removed exact duplicate rows", count=dup)
    else:
        df = df.reset_index(drop=True)

    thr = cfg.missing_drop_col_threshold
    heavy = [c for c in df.columns if df[c].isna().mean() > thr]
    if heavy:
        df = df.drop(columns=heavy)
        res.dropped_columns = heavy
        for c in heavy:
            res.add("columns", f"Dropped: more than {thr:.0%} missing", c, res.missing_before[c])

    schema = {c: _classify(df[c], c, cfg) for c in df.columns}
    _flag_outliers(df, schema, cfg, res)
    _impute(df, schema, cfg, res)
    schema = {c: _classify(df[c], c, cfg) for c in df.columns}

    res.df, res.schema, res.rows_out = df, schema, len(df)
    if not res.log:
        res.add("summary", "Data was already clean; no changes needed")
    return res
