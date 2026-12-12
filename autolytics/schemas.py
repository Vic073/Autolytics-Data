"""Typed data contracts shared across pipeline stages, modeling, reporting, and UI."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Canonical column types understood across the pipeline.
NUMERIC = "numeric"
CATEGORICAL = "categorical"
DATETIME = "datetime"
BOOLEAN = "boolean"
TEXT = "text"
ID = "id"
CONSTANT = "constant"

VALID_KINDS = (NUMERIC, CATEGORICAL, DATETIME, BOOLEAN, TEXT, ID, CONSTANT)


@dataclass
class LoadInfo:
    source: str
    fmt: str
    encoding: str | None = None
    delimiter: str | None = None
    sheet: str | None = None
    notes: list[str] = field(default_factory=list)
    rows_loaded: int = 0
    columns_loaded: int = 0
    bad_lines_skipped: int = 0


@dataclass
class CleanResult:
    df: pd.DataFrame
    schema: dict[str, str]
    log: list[dict[str, Any]] = field(default_factory=list)
    outliers: dict[str, dict[str, Any]] = field(default_factory=dict)
    missing_before: dict[str, int] = field(default_factory=dict)
    renamed: dict[str, str] = field(default_factory=dict)
    dropped_columns: list[str] = field(default_factory=list)
    imputed_rows: dict[str, list[int]] = field(default_factory=dict)
    coerced_missing: dict[str, int] = field(default_factory=dict)
    rows_in: int = 0
    rows_out: int = 0

    def add(self, step: str, action: str, column: str | None = None, count: int | None = None) -> None:
        self.log.append({"step": step, "column": column, "action": action, "count": count})


@dataclass
class QualityIssue:
    severity: str  # "info" | "warning" | "error"
    code: str
    message: str
    column: str | None = None
    metric: float | int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "severity": self.severity,
            "code": self.code,
            "column": self.column,
            "message": self.message,
            "metric": self.metric,
        }


@dataclass
class ValidationReport:
    score: float
    passed: bool
    issues: list[QualityIssue] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "score": round(self.score, 1),
            "passed": self.passed,
            "summary": self.summary,
            "issues": [i.to_dict() for i in self.issues],
        }


@dataclass
class Analysis:
    overview: dict[str, Any] = field(default_factory=dict)
    numeric: dict[str, dict[str, Any]] = field(default_factory=dict)
    categorical: dict[str, dict[str, Any]] = field(default_factory=dict)
    datetime: dict[str, dict[str, Any]] = field(default_factory=dict)
    corr_pairs: list[dict[str, Any]] = field(default_factory=list)
    group_effects: list[dict[str, Any]] = field(default_factory=list)
    cat_associations: list[dict[str, Any]] = field(default_factory=list)
    trends: list[dict[str, Any]] = field(default_factory=list)
    target_ranking: list[dict[str, Any]] = field(default_factory=list)
    insights: list[dict[str, str]] = field(default_factory=list)


@dataclass
class Chart:
    id: str
    section: str
    title: str
    caption: str
    fig: Any


@dataclass
class ModelMetrics:
    test_r2: float
    test_rmse: float
    test_mae: float
    test_mape: float | None
    test_explained_variance: float
    train_r2: float
    cv_r2_mean: float | None
    cv_r2_std: float | None
    cv_rmse_mean: float | None
    fit_time_s: float
    overfit_gap: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "test_r2": self.test_r2,
            "test_rmse": self.test_rmse,
            "test_mae": self.test_mae,
            "test_mape": self.test_mape,
            "test_explained_variance": self.test_explained_variance,
            "train_r2": self.train_r2,
            "cv_r2_mean": self.cv_r2_mean,
            "cv_r2_std": self.cv_r2_std,
            "cv_rmse_mean": self.cv_rmse_mean,
            "fit_time_s": self.fit_time_s,
            "overfit_gap": self.overfit_gap,
        }


@dataclass
class FeatureContribution:
    feature: str
    importance: float
    raw_value: float
    direction: str  # "positive" | "negative" | "nonlinear"

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature": self.feature,
            "importance": self.importance,
            "raw_value": self.raw_value,
            "direction": self.direction,
        }


@dataclass
class ModelResult:
    key: str
    name: str
    family: str  # "linear" | "tree"
    pipeline: Any
    metrics: ModelMetrics
    feature_contributions: list[FeatureContribution] = field(default_factory=list)
    y_test: list[float] = field(default_factory=list)
    y_pred: list[float] = field(default_factory=list)
    residuals: list[float] = field(default_factory=list)
    hyperparams: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


@dataclass
class FeatureSpec:
    name: str
    kind: str
    nullable: bool = True
    numeric_min: float | None = None
    numeric_max: float | None = None
    numeric_median: float | None = None
    is_integer: bool = False
    categories: list[str] = field(default_factory=list)
    default_value: Any = None


@dataclass
class ModelingSummary:
    target: str
    task_type: str = "regression"
    best_model_key: str = ""
    models: dict[str, ModelResult] = field(default_factory=dict)
    feature_specs: list[FeatureSpec] = field(default_factory=list)
    feature_columns: list[str] = field(default_factory=list)
    excluded_columns: dict[str, str] = field(default_factory=dict)
    rows_used: int = 0
    rows_dropped_missing_target: int = 0
    train_rows: int = 0
    test_rows: int = 0
    split_strategy: str = "random"
    cv_folds: int = 0
    warnings: list[str] = field(default_factory=list)
    target_stats: dict[str, float] = field(default_factory=dict)

    @property
    def best_model(self) -> ModelResult | None:
        return self.models.get(self.best_model_key)

    def leaderboard(self) -> list[dict[str, Any]]:
        rows = []
        for key, m in self.models.items():
            mt = m.metrics
            rows.append({
                "key": key,
                "model": m.name,
                "family": m.family,
                "cv_r2_mean": mt.cv_r2_mean,
                "cv_r2_std": mt.cv_r2_std,
                "test_r2": mt.test_r2,
                "test_rmse": mt.test_rmse,
                "test_mae": mt.test_mae,
                "test_mape": mt.test_mape,
                "train_r2": mt.train_r2,
                "overfit_gap": mt.overfit_gap,
                "fit_time_s": mt.fit_time_s,
                "is_best": key == self.best_model_key,
            })
        rows.sort(
            key=lambda r: (
                r["cv_r2_mean"] if r["cv_r2_mean"] is not None else r["test_r2"],
                r["test_r2"],
            ),
            reverse=True,
        )
        return rows

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "task_type": self.task_type,
            "best_model_key": self.best_model_key,
            "rows_used": self.rows_used,
            "rows_dropped_missing_target": self.rows_dropped_missing_target,
            "train_rows": self.train_rows,
            "test_rows": self.test_rows,
            "split_strategy": self.split_strategy,
            "cv_folds": self.cv_folds,
            "feature_columns": self.feature_columns,
            "excluded_columns": self.excluded_columns,
            "target_stats": self.target_stats,
            "warnings": self.warnings,
            "leaderboard": self.leaderboard(),
            "models": {
                k: {
                    "name": v.name,
                    "family": v.family,
                    "metrics": v.metrics.to_dict(),
                    "hyperparams": v.hyperparams,
                    "warnings": v.warnings,
                    "top_features": [fc.to_dict() for fc in v.feature_contributions[:15]],
                }
                for k, v in self.models.items()
            },
        }


@dataclass
class PredictionResult:
    predicted_value: float
    model_key: str
    model_name: str
    target: str
    lower_bound: float | None = None
    upper_bound: float | None = None
    warnings: list[str] = field(default_factory=list)


@dataclass
class PipelineResult:
    raw: Any
    info: LoadInfo
    cleaned: CleanResult
    analysis: Analysis
    charts: list[Chart]
    config: Any
    outputs: dict[str, Path]
    pii: dict[str, str] | None = None
    validation: ValidationReport | None = None
    modeling: ModelingSummary | None = None

    @property
    def df(self):
        return self.cleaned.df
