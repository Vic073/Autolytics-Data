"""Leakage-safe feature selection and scikit-learn preprocessing transformers."""
from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ..schemas import (
    BOOLEAN,
    CATEGORICAL,
    CONSTANT,
    DATETIME,
    ID,
    TEXT,
    CleanResult,
    FeatureSpec,
)


class DatetimeFeatureExtractor(BaseEstimator, TransformerMixin):
    """Expand datetime columns into calendar and linear trend numeric features."""

    _SUFFIXES = ("year", "month", "day", "dayofweek", "is_weekend", "days_since_epoch")

    def fit(self, X: Any, y: Any = None):
        df = self._to_frame(X)
        self.feature_names_in_ = np.asarray(list(df.columns), dtype=object)
        return self

    def transform(self, X: Any) -> np.ndarray:
        df = self._to_frame(X)
        parts: list[np.ndarray] = []
        for col in df.columns:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                s = pd.to_datetime(df[col], errors="coerce")
            if getattr(s.dt, "tz", None) is not None:
                s = s.dt.tz_convert("UTC").dt.tz_localize(None)
            epoch = pd.Timestamp("1970-01-01")
            days = (s - epoch).dt.total_seconds() / 86400.0
            arr = np.column_stack([
                s.dt.year.to_numpy(dtype="float64", na_value=np.nan),
                s.dt.month.to_numpy(dtype="float64", na_value=np.nan),
                s.dt.day.to_numpy(dtype="float64", na_value=np.nan),
                s.dt.day_of_week.to_numpy(dtype="float64", na_value=np.nan),
                (s.dt.day_of_week >= 5).astype("float64").where(s.notna(), np.nan).to_numpy(dtype="float64"),
                days.to_numpy(dtype="float64", na_value=np.nan),
            ])
            parts.append(arr)
        return np.hstack(parts) if parts else np.empty((len(df), 0), dtype="float64")

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        cols = list(input_features) if input_features is not None else list(getattr(self, "feature_names_in_", []))
        names = [f"{c}_{sfx}" for c in cols for sfx in self._SUFFIXES]
        return np.asarray(names, dtype=object)

    @staticmethod
    def _to_frame(X: Any) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return X
        return pd.DataFrame(X)


class BooleanToFloatTransformer(BaseEstimator, TransformerMixin):
    """Safely convert boolean / yes-no values to float (1.0, 0.0, NaN)."""

    _TRUE = {"true", "yes", "y", "1", "1.0", "t", "positive", "pos"}
    _FALSE = {"false", "no", "n", "0", "0.0", "f", "negative", "neg"}

    def fit(self, X: Any, y: Any = None):
        df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        self.feature_names_in_ = np.asarray(list(df.columns), dtype=object)
        return self

    def transform(self, X: Any) -> np.ndarray:
        df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        out = np.full((len(df), df.shape[1]), np.nan, dtype="float64")
        for j, col in enumerate(df.columns):
            for i, val in enumerate(df[col]):
                if pd.isna(val):
                    continue
                if isinstance(val, (bool, np.bool_)):
                    out[i, j] = 1.0 if val else 0.0
                elif isinstance(val, (int, float, np.number)):
                    out[i, j] = 1.0 if float(val) != 0.0 else 0.0
                else:
                    tok = str(val).strip().lower()
                    if tok in self._TRUE:
                        out[i, j] = 1.0
                    elif tok in self._FALSE:
                        out[i, j] = 0.0
        return out

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        cols = list(input_features) if input_features is not None else list(getattr(self, "feature_names_in_", []))
        return np.asarray(cols, dtype=object)


class CategoricalStringCaster(BaseEstimator, TransformerMixin):
    """Cast non-null categorical values to strings while preserving missing entries as None."""

    def fit(self, X: Any, y: Any = None):
        df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        self.feature_names_in_ = np.asarray(list(df.columns), dtype=object)
        return self

    def transform(self, X: Any) -> np.ndarray:
        df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        out = np.empty((len(df), df.shape[1]), dtype=object)
        for j, col in enumerate(df.columns):
            out[:, j] = [None if pd.isna(v) else str(v) for v in df[col]]
        return out

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        cols = list(input_features) if input_features is not None else list(getattr(self, "feature_names_in_", []))
        return np.asarray(cols, dtype=object)


def eligible_regression_targets(res: CleanResult) -> list[str]:
    """Return columns suitable as regression targets (numeric, non-ID, non-constant)."""
    df = res.df
    eligible: list[str] = []
    for col in df.columns:
        if res.schema.get(col) == ID:
            continue
        s = df[col]
        if pd.api.types.is_bool_dtype(s) or res.schema.get(col) == BOOLEAN:
            continue
        if not pd.api.types.is_numeric_dtype(s):
            continue
        nn = s.dropna()
        if len(nn) >= 10 and nn.nunique() > 1:
            eligible.append(col)
    return eligible


def select_features(
    res: CleanResult,
    target: str,
    exclude_features: list[str] | None = None,
) -> tuple[list[str], dict[str, str]]:
    """Select predictive feature columns and document why any column was excluded."""
    df = res.df
    excluded_set = set()
    for col in exclude_features or []:
        if col in df.columns:
            excluded_set.add(col)
        elif col in res.renamed:
            excluded_set.add(res.renamed[col])

    features: list[str] = []
    excluded: dict[str, str] = {}

    for col in df.columns:
        kind = res.schema.get(col, CATEGORICAL)
        if col == target:
            excluded[col] = "target column"
        elif col in excluded_set:
            excluded[col] = "excluded by configuration"
        elif kind == ID:
            excluded[col] = "identifier column (ID)"
        elif kind == CONSTANT:
            excluded[col] = "constant / zero variance"
        elif kind == TEXT:
            excluded[col] = "high-cardinality free text"
        else:
            features.append(col)
    return features, excluded


def build_preprocessor(
    df: pd.DataFrame,
    schema: dict[str, str],
    feature_cols: list[str],
) -> tuple[ColumnTransformer, dict[str, list[str]], dict[str, str]]:
    """Build a leakage-safe sklearn ColumnTransformer and source-feature mapping."""
    num_cols: list[str] = []
    dt_cols: list[str] = []
    bool_cols: list[str] = []
    cat_cols: list[str] = []

    for col in feature_cols:
        kind = schema.get(col, CATEGORICAL)
        if kind == DATETIME:
            dt_cols.append(col)
        elif kind == BOOLEAN or pd.api.types.is_bool_dtype(df[col]):
            bool_cols.append(col)
        elif pd.api.types.is_numeric_dtype(df[col]):
            num_cols.append(col)
        else:
            cat_cols.append(col)

    transformers = []
    parent_map: dict[str, str] = {}

    if num_cols:
        num_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        transformers.append(("num", num_pipe, num_cols))
        for c in num_cols:
            parent_map[c] = c

    if dt_cols:
        dt_pipe = Pipeline([
            ("dt", DatetimeFeatureExtractor()),
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        transformers.append(("dt", dt_pipe, dt_cols))
        for c in dt_cols:
            for sfx in DatetimeFeatureExtractor._SUFFIXES:
                parent_map[f"{c}_{sfx}"] = c

    if bool_cols:
        bool_pipe = Pipeline([
            ("bool", BooleanToFloatTransformer()),
            ("imputer", SimpleImputer(strategy="most_frequent")),
        ])
        transformers.append(("bool", bool_pipe, bool_cols))
        for c in bool_cols:
            parent_map[c] = c

    if cat_cols:
        cat_pipe = Pipeline([
            ("cast", CategoricalStringCaster()),
            ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
            ("ohe", OneHotEncoder(handle_unknown="infrequent_if_exist", max_categories=25, sparse_output=False)),
        ])
        transformers.append(("cat", cat_pipe, cat_cols))

    ct = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )
    groups = {
        "numeric": num_cols,
        "datetime": dt_cols,
        "boolean": bool_cols,
        "categorical": cat_cols,
    }
    return ct, groups, parent_map


def resolve_parent_feature(encoded_name: str, feature_cols: list[str], parent_map: dict[str, str]) -> str:
    """Map an encoded ColumnTransformer output column back to its original DataFrame column."""
    if encoded_name in parent_map:
        return parent_map[encoded_name]
    # OneHotEncoder names take the form '<col>_<category>'
    matches = [c for c in feature_cols if encoded_name == c or encoded_name.startswith(f"{c}_")]
    if matches:
        return max(matches, key=len)
    return encoded_name


def build_feature_specs(
    df: pd.DataFrame,
    schema: dict[str, str],
    feature_cols: list[str],
) -> list[FeatureSpec]:
    """Build per-feature schema & summary metadata for prediction validation and UI forms."""
    specs: list[FeatureSpec] = []
    for col in feature_cols:
        kind = schema.get(col, CATEGORICAL)
        s = df[col]
        nn = s.dropna()
        if kind == DATETIME:
            med_date = nn.sort_values().iloc[len(nn) // 2].date().isoformat() if not nn.empty else "2025-01-01"
            specs.append(FeatureSpec(
                name=col,
                kind=DATETIME,
                default_value=med_date,
            ))
        elif kind == BOOLEAN or pd.api.types.is_bool_dtype(s):
            mode_val = bool(nn.mode().iloc[0]) if not nn.empty else False
            specs.append(FeatureSpec(
                name=col,
                kind=BOOLEAN,
                categories=["True", "False"],
                default_value=mode_val,
            ))
        elif pd.api.types.is_numeric_dtype(s):
            is_int = bool(not nn.empty and (nn % 1 == 0).all())
            vmin = float(nn.min()) if not nn.empty else 0.0
            vmax = float(nn.max()) if not nn.empty else 1.0
            vmed = float(nn.median()) if not nn.empty else 0.0
            specs.append(FeatureSpec(
                name=col,
                kind="numeric",
                numeric_min=vmin,
                numeric_max=vmax,
                numeric_median=vmed,
                is_integer=is_int,
                default_value=int(round(vmed)) if is_int else round(vmed, 4),
            ))
        else:
            cats = [str(v) for v in nn.astype(str).value_counts().index.tolist()[:50]]
            default_cat = cats[0] if cats else "Unknown"
            specs.append(FeatureSpec(
                name=col,
                kind=CATEGORICAL,
                categories=cats,
                default_value=default_cat,
            ))
    return specs
