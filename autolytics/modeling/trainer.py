"""Train, cross-validate, evaluate, and rank regression models."""
from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    explained_variance_score,
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import KFold, TimeSeriesSplit, cross_validate, train_test_split
from sklearn.pipeline import Pipeline

from ..config import Config
from ..schemas import (
    DATETIME,
    CleanResult,
    FeatureContribution,
    ModelMetrics,
    ModelingSummary,
    ModelResult,
)
from .features import (
    build_feature_specs,
    build_preprocessor,
    eligible_regression_targets,
    resolve_parent_feature,
    select_features,
)
from .registry import MODEL_SPECS, build_estimator


def _safe_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float | None:
    mask = np.abs(y_true) > 1e-9
    if not np.any(mask):
        return None
    val = float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0)
    return None if np.isnan(val) or np.isinf(val) else round(val, 2)


def _round_metric(x: float, n: int = 4) -> float:
    return round(float(x), n) if np.isfinite(x) else 0.0


def _extract_contributions(
    fitted_pipe: Pipeline,
    family: str,
    feature_cols: list[str],
    parent_map: dict[str, str],
) -> list[FeatureContribution]:
    prep = fitted_pipe.named_steps["prep"]
    est = fitted_pipe.named_steps["model"]
    try:
        out_names = [str(n) for n in prep.get_feature_names_out()]
    except Exception:
        out_names = list(feature_cols)

    if family == "linear" and hasattr(est, "coef_"):
        raw_vals = np.asarray(est.coef_, dtype="float64").ravel()
    elif hasattr(est, "feature_importances_"):
        raw_vals = np.asarray(est.feature_importances_, dtype="float64").ravel()
    else:
        return []

    if len(raw_vals) != len(out_names):
        return []

    grouped_abs: dict[str, float] = {}
    grouped_signed: dict[str, float] = {}
    for name, val in zip(out_names, raw_vals):
        parent = resolve_parent_feature(name, feature_cols, parent_map)
        grouped_abs[parent] = grouped_abs.get(parent, 0.0) + abs(float(val))
        # For linear models, keep dominant signed contribution per parent column.
        if abs(float(val)) >= abs(grouped_signed.get(parent, 0.0)):
            grouped_signed[parent] = float(val)

    total = sum(grouped_abs.values()) or 1.0
    contributions: list[FeatureContribution] = []
    for feat, abs_val in grouped_abs.items():
        if family == "linear":
            signed = grouped_signed[feat]
            direction = "positive" if signed >= 0 else "negative"
            raw_v = signed
        else:
            direction = "nonlinear"
            raw_v = abs_val
        contributions.append(
            FeatureContribution(
                feature=feat,
                importance=round(abs_val / total, 4),
                raw_value=round(raw_v, 4),
                direction=direction,
            )
        )
    contributions.sort(key=lambda c: -c.importance)
    return contributions


def _resolve_target_name(res: CleanResult, cfg: Config, target: str | None) -> str:
    df = res.df
    if target:
        if target in df.columns:
            return target
        if target in res.renamed and res.renamed[target] in df.columns:
            return res.renamed[target]
        raise ValueError(f"Target column {target!r} not found in cleaned data.")
    if cfg.target:
        if cfg.target in df.columns:
            return cfg.target
        if cfg.target in res.renamed and res.renamed[cfg.target] in df.columns:
            return res.renamed[cfg.target]
        raise ValueError(f"Configured target {cfg.target!r} not found in cleaned data.")
    eligible = eligible_regression_targets(res)
    if not eligible:
        raise ValueError("No eligible numeric target columns found for regression modeling.")
    return eligible[-1]


def train_regression_suite(
    res: CleanResult,
    cfg: Config | None = None,
    target: str | None = None,
) -> ModelingSummary:
    """Train Linear, Ridge, Lasso, Random Forest, and Gradient Boosting regression models."""
    cfg = cfg or Config()
    resolved_target = _resolve_target_name(res, cfg, target)
    eligible = eligible_regression_targets(res)
    if resolved_target not in eligible:
        raise ValueError(
            f"Target {resolved_target!r} is not eligible for regression (requires numeric non-ID, "
            f"non-constant column with >=10 values). Eligible numeric columns: {eligible}"
        )

    df = res.df.copy()
    imputed_target_idx = set(res.imputed_rows.get(resolved_target, []))
    valid_mask = df[resolved_target].notna() & np.isfinite(
        pd.to_numeric(df[resolved_target], errors="coerce").to_numpy(dtype="float64", na_value=np.nan)
    )
    if imputed_target_idx:
        valid_mask &= ~df.index.isin(imputed_target_idx)

    dropped_missing_target = int((~valid_mask).sum())
    df_valid = df.loc[valid_mask].reset_index(drop=True)
    if len(df_valid) < 10:
        raise ValueError(
            f"Only {len(df_valid)} valid non-imputed rows remain for target {resolved_target!r} "
            "(minimum 10 required for training and evaluation)."
        )

    feature_cols, excluded = select_features(res, resolved_target, cfg.exclude_features)
    if not feature_cols:
        raise ValueError(
            f"No predictive feature columns remain after excluding target and non-predictive columns: {excluded}"
        )

    summary_warnings: list[str] = []
    if dropped_missing_target > 0:
        summary_warnings.append(
            f"Excluded {dropped_missing_target} row(s) where target '{resolved_target}' was missing/imputed "
            "to prevent synthetic target leakage."
        )
    if len(df_valid) < 40:
        summary_warnings.append(
            f"Small sample size ({len(df_valid)} rows): treat test R² and error metrics cautiously."
        )

    X = df_valid[feature_cols]
    y = df_valid[resolved_target].astype("float64")

    # Split strategy: time-ordered when requested and a datetime column is available; otherwise random.
    dt_features = [c for c in feature_cols if res.schema.get(c) == DATETIME]
    split_strategy = cfg.split_strategy
    if split_strategy == "time" and dt_features:
        order = df_valid[dt_features[0]].sort_values(kind="mergesort").index
        X = X.loc[order].reset_index(drop=True)
        y = y.loc[order].reset_index(drop=True)
        n_test = max(2, int(round(len(df_valid) * cfg.test_size)))
        n_test = min(n_test, len(df_valid) - 5)
        split_idx = len(df_valid) - n_test
        X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    else:
        if split_strategy == "time" and not dt_features:
            summary_warnings.append("Time-ordered split requested, but no datetime feature exists; used random split.")
            split_strategy = "random"
        test_n = max(2, int(round(len(df_valid) * cfg.test_size)))
        test_n = min(test_n, len(df_valid) - 5)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_n, random_state=cfg.random_state
        )

    # Check for near-perfect linear leakage among numeric features on training set.
    for col in feature_cols:
        if pd.api.types.is_numeric_dtype(X_train[col]) and not pd.api.types.is_bool_dtype(X_train[col]):
            pair = pd.DataFrame({"x": X_train[col], "y": y_train}).dropna()
            if len(pair) >= 5 and pair["x"].nunique() > 1 and pair["y"].nunique() > 1:
                corr = abs(float(pair["x"].corr(pair["y"])))
                if np.isfinite(corr) and corr >= 0.995:
                    summary_warnings.append(
                        f"Potential target leakage: '{col}' has |r| = {corr:.4f} with '{resolved_target}'. "
                        "Consider excluding it if it is derived from the target."
                    )

    preprocessor, _, parent_map = build_preprocessor(df_valid, res.schema, feature_cols)
    feature_specs = build_feature_specs(df_valid, res.schema, feature_cols)

    # Cross-validation setup strictly inside the training fold.
    n_train = len(X_train)
    actual_cv = 0
    cv_splitter = None
    if n_train >= 12:
        actual_cv = min(cfg.cv_folds, max(2, n_train // 4))
        if actual_cv >= 2:
            if split_strategy == "time":
                cv_splitter = TimeSeriesSplit(n_splits=actual_cv)
            else:
                cv_splitter = KFold(n_splits=actual_cv, shuffle=True, random_state=cfg.random_state)

    models_out: dict[str, ModelResult] = {}
    y_train_arr = y_train.to_numpy(dtype="float64")
    y_test_arr = y_test.to_numpy(dtype="float64")

    for model_key in cfg.models:
        spec = MODEL_SPECS[model_key]
        estimator, hyperparams = build_estimator(model_key, cfg, n_train)
        pipe = Pipeline([
            ("prep", clone(preprocessor)),
            ("model", estimator),
        ])

        model_warnings: list[str] = []
        cv_r2_mean = cv_r2_std = cv_rmse_mean = None

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            if cv_splitter is not None:
                try:
                    cv_res = cross_validate(
                        clone(pipe),
                        X_train,
                        y_train_arr,
                        cv=cv_splitter,
                        scoring={"r2": "r2", "rmse": "neg_root_mean_squared_error"},
                        error_score=np.nan,
                    )
                    r2_vals = cv_res["test_r2"][np.isfinite(cv_res["test_r2"])]
                    rmse_vals = -cv_res["test_rmse"][np.isfinite(cv_res["test_rmse"])]
                    if len(r2_vals):
                        cv_r2_mean = _round_metric(float(np.mean(r2_vals)))
                        cv_r2_std = _round_metric(float(np.std(r2_vals)))
                    if len(rmse_vals):
                        cv_rmse_mean = _round_metric(float(np.mean(rmse_vals)))
                except Exception as exc:
                    model_warnings.append(f"Cross-validation skipped: {exc}")

            t0 = time.perf_counter()
            pipe.fit(X_train, y_train_arr)
            fit_time = round(time.perf_counter() - t0, 4)

            if any("ConvergenceWarning" in w.category.__name__ for w in caught):
                model_warnings.append("Model reached max iterations before full convergence.")

        fitted_est = pipe.named_steps["model"]
        if hasattr(fitted_est, "alpha_"):
            hyperparams["selected_alpha"] = round(float(fitted_est.alpha_), 6)

        y_train_pred = pipe.predict(X_train)
        y_test_pred = pipe.predict(X_test)
        residuals = y_test_arr - y_test_pred

        train_r2 = _round_metric(r2_score(y_train_arr, y_train_pred))
        test_r2 = _round_metric(r2_score(y_test_arr, y_test_pred))
        test_rmse = _round_metric(root_mean_squared_error(y_test_arr, y_test_pred))
        test_mae = _round_metric(mean_absolute_error(y_test_arr, y_test_pred))
        test_mape = _safe_mape(y_test_arr, y_test_pred)
        test_ev = _round_metric(explained_variance_score(y_test_arr, y_test_pred))
        overfit_gap = round(train_r2 - test_r2, 4)

        if overfit_gap > 0.25 and train_r2 > 0.5:
            model_warnings.append(
                f"Possible overfitting: train R² ({train_r2:.2f}) exceeds test R² ({test_r2:.2f}) by {overfit_gap:.2f}."
            )
        if test_r2 < 0:
            model_warnings.append(
                f"Negative test R² ({test_r2:.2f}): model performs worse than predicting the constant target mean."
            )

        contributions = _extract_contributions(pipe, spec.family, feature_cols, parent_map)

        models_out[model_key] = ModelResult(
            key=model_key,
            name=spec.name,
            family=spec.family,
            pipeline=pipe,
            metrics=ModelMetrics(
                test_r2=test_r2,
                test_rmse=test_rmse,
                test_mae=test_mae,
                test_mape=test_mape,
                test_explained_variance=test_ev,
                train_r2=train_r2,
                cv_r2_mean=cv_r2_mean,
                cv_r2_std=cv_r2_std,
                cv_rmse_mean=cv_rmse_mean,
                fit_time_s=fit_time,
                overfit_gap=overfit_gap,
            ),
            feature_contributions=contributions,
            y_test=[round(float(v), 4) for v in y_test_arr],
            y_pred=[round(float(v), 4) for v in y_test_pred],
            residuals=[round(float(v), 4) for v in residuals],
            hyperparams=hyperparams,
            warnings=model_warnings,
        )

    best_key = ""
    if models_out:
        best_key = max(
            models_out.keys(),
            key=lambda k: (
                models_out[k].metrics.cv_r2_mean
                if models_out[k].metrics.cv_r2_mean is not None
                else models_out[k].metrics.test_r2,
                models_out[k].metrics.test_r2,
                -models_out[k].metrics.test_rmse,
            ),
        )

    target_stats = {
        "min": round(float(y.min()), 4),
        "max": round(float(y.max()), 4),
        "mean": round(float(y.mean()), 4),
        "median": round(float(y.median()), 4),
        "std": round(float(y.std()), 4) if len(y) > 1 else 0.0,
    }

    return ModelingSummary(
        target=resolved_target,
        task_type="regression",
        best_model_key=best_key,
        models=models_out,
        feature_specs=feature_specs,
        feature_columns=feature_cols,
        excluded_columns=excluded,
        rows_used=len(df_valid),
        rows_dropped_missing_target=dropped_missing_target,
        train_rows=len(X_train),
        test_rows=len(X_test),
        split_strategy=split_strategy,
        cv_folds=actual_cv,
        warnings=summary_warnings,
        target_stats=target_stats,
    )
