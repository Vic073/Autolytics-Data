"""Single-record, multi-model, batch prediction, and model serialization helpers."""
from __future__ import annotations

import io
import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from ..schemas import (
    BOOLEAN,
    CATEGORICAL,
    DATETIME,
    FeatureSpec,
    ModelingSummary,
    ModelResult,
    PredictionResult,
)

BUNDLE_VERSION = "1.0"


def _snake(name: str) -> str:
    s = re.sub(r"[^0-9a-zA-Z]+", "_", str(name).strip())
    s = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", s)
    return s.strip("_").lower() or "column"


def _coerce_single_input(
    inputs: dict[str, Any],
    specs: list[FeatureSpec],
) -> tuple[pd.DataFrame, list[str]]:
    row: dict[str, Any] = {}
    warnings: list[str] = []

    for spec in specs:
        val = inputs.get(spec.name, spec.default_value)
        if val is None or (isinstance(val, float) and np.isnan(val)):
            row[spec.name] = np.nan if spec.kind != CATEGORICAL else spec.default_value
            continue

        if spec.kind == DATETIME:
            row[spec.name] = str(val)
        elif spec.kind == BOOLEAN:
            if isinstance(val, (bool, np.bool_)):
                row[spec.name] = bool(val)
            else:
                row[spec.name] = str(val).strip().lower() in {"true", "yes", "y", "1", "t", "positive", "pos"}
        elif spec.kind == "numeric":
            try:
                num = float(val)
            except (TypeError, ValueError):
                warnings.append(f"Could not parse '{spec.name}' value {val!r} as a number; imputed median.")
                num = np.nan
            if np.isfinite(num) and spec.numeric_min is not None and spec.numeric_max is not None:
                if num < spec.numeric_min or num > spec.numeric_max:
                    warnings.append(
                        f"'{spec.name}' ({num:g}) is outside observed training range "
                        f"[{spec.numeric_min:g}, {spec.numeric_max:g}] (extrapolation)."
                    )
            row[spec.name] = num
        else:
            s_val = str(val)
            if spec.categories and s_val not in spec.categories:
                warnings.append(
                    f"Category {s_val!r} for '{spec.name}' was unseen during training; mapped safely."
                )
            row[spec.name] = s_val

    return pd.DataFrame([row]), warnings


def _prediction_interval(model: ModelResult, X_row: pd.DataFrame, pred: float) -> tuple[float | None, float | None]:
    """Estimate an approximate 95% prediction interval from held-out RMSE (and tree variance when available)."""
    rmse = model.metrics.test_rmse
    if not np.isfinite(rmse) or rmse <= 0:
        return None, None
    spread = rmse
    est = model.pipeline.named_steps.get("model")
    prep = model.pipeline.named_steps.get("prep")
    if model.key == "random_forest" and hasattr(est, "estimators_") and prep is not None:
        try:
            Xt = prep.transform(X_row)
            tree_preds = np.array([t.predict(Xt)[0] for t in est.estimators_], dtype="float64")
            spread = float(np.sqrt(rmse**2 + np.var(tree_preds)))
        except Exception:
            spread = rmse
    margin = 1.96 * spread
    return round(pred - margin, 4), round(pred + margin, 4)


def predict_one(
    summary: ModelingSummary,
    inputs: dict[str, Any],
    model_key: str | None = None,
) -> PredictionResult:
    """Predict target value for a single feature dictionary using a trained model."""
    key = model_key or summary.best_model_key
    if key not in summary.models:
        raise ValueError(f"Model {key!r} is not trained. Available: {list(summary.models)}")
    model = summary.models[key]
    X_row, warnings = _coerce_single_input(inputs, summary.feature_specs)
    pred = float(model.pipeline.predict(X_row)[0])
    lo, hi = _prediction_interval(model, X_row, pred)
    return PredictionResult(
        predicted_value=round(pred, 4),
        model_key=model.key,
        model_name=model.name,
        target=summary.target,
        lower_bound=lo,
        upper_bound=hi,
        warnings=warnings,
    )


def predict_all_models(
    summary: ModelingSummary,
    inputs: dict[str, Any],
) -> list[PredictionResult]:
    """Generate predictions from all trained regression models for side-by-side comparison."""
    results: list[PredictionResult] = []
    for row in summary.leaderboard():
        results.append(predict_one(summary, inputs, model_key=row["key"]))
    return results


def _align_dataframe_to_features(
    df_new: pd.DataFrame,
    feature_columns: list[str],
    feature_specs: list[FeatureSpec],
) -> tuple[pd.DataFrame, list[str]]:
    """Align an incoming raw or cleaned DataFrame to expected model feature columns."""
    df_work = df_new.copy()
    warnings: list[str] = []

    col_lookup: dict[str, str] = {}
    for c in df_work.columns:
        col_lookup.setdefault(str(c), str(c))
        col_lookup.setdefault(_snake(str(c)), str(c))

    spec_by_name = {s.name: s for s in feature_specs}
    aligned = pd.DataFrame(index=df_work.index)
    missing_cols: list[str] = []

    for feat in feature_columns:
        src_col = col_lookup.get(feat)
        if src_col is None:
            missing_cols.append(feat)
            aligned[feat] = np.nan
            continue
        series = df_work[src_col]
        spec = spec_by_name.get(feat)
        if spec and spec.kind == "numeric" and not pd.api.types.is_numeric_dtype(series):
            series = pd.to_numeric(
                series.astype(str).str.replace(r"[,\s$£€¥%]", "", regex=True),
                errors="coerce",
            )
        aligned[feat] = series

    if missing_cols:
        warnings.append(
            f"Input dataset is missing {len(missing_cols)} training feature(s): {', '.join(missing_cols)}. "
            "Missing features were imputed using training defaults."
        )
    return aligned, warnings


def predict_batch(
    summary: ModelingSummary,
    df_new: pd.DataFrame,
    model_key: str | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Run batch predictions over a DataFrame, returning a copy with predicted_<target> appended."""
    if df_new.empty:
        raise ValueError("Cannot run batch prediction on an empty table.")
    key = model_key or summary.best_model_key
    if key not in summary.models:
        raise ValueError(f"Model {key!r} is not trained. Available: {list(summary.models)}")

    model = summary.models[key]
    aligned, warnings = _align_dataframe_to_features(df_new, summary.feature_columns, summary.feature_specs)
    preds = model.pipeline.predict(aligned)

    out = df_new.copy()
    pred_col = f"predicted_{summary.target}"
    out[pred_col] = np.round(preds, 4)
    return out, warnings


def build_model_bundle(summary: ModelingSummary, model_key: str | None = None) -> dict[str, Any]:
    """Package a trained model pipeline and schema metadata into a serializable bundle."""
    key = model_key or summary.best_model_key
    if key not in summary.models:
        raise ValueError(f"Model {key!r} is not trained. Available: {list(summary.models)}")
    model = summary.models[key]
    return {
        "bundle_version": BUNDLE_VERSION,
        "target": summary.target,
        "model_key": model.key,
        "model_name": model.name,
        "pipeline": model.pipeline,
        "feature_columns": summary.feature_columns,
        "feature_specs": summary.feature_specs,
        "metrics": model.metrics.to_dict(),
        "target_stats": summary.target_stats,
    }


def save_model_bundle(summary: ModelingSummary, path: str | Path, model_key: str | None = None) -> Path:
    bundle = build_model_bundle(summary, model_key)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out)
    return out


def export_model_bytes(summary: ModelingSummary, model_key: str | None = None) -> bytes:
    bundle = build_model_bundle(summary, model_key)
    buf = io.BytesIO()
    joblib.dump(bundle, buf)
    return buf.getvalue()


def load_model_bundle(path: str | Path) -> dict[str, Any]:
    bundle = joblib.load(Path(path))
    required = {"pipeline", "target", "feature_columns", "feature_specs"}
    if not isinstance(bundle, dict) or not required <= set(bundle):
        raise ValueError("Invalid autolytics model bundle file.")
    return bundle


def predict_from_bundle(bundle: dict[str, Any], df_new: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Run batch predictions directly from a loaded .joblib model bundle."""
    if df_new.empty:
        raise ValueError("Cannot run prediction on an empty table.")
    aligned, warnings = _align_dataframe_to_features(
        df_new,
        bundle["feature_columns"],
        bundle["feature_specs"],
    )
    preds = bundle["pipeline"].predict(aligned)
    out = df_new.copy()
    out[f"predicted_{bundle['target']}"] = np.round(preds, 4)
    return out, warnings
