"""Pipeline configuration. Every option has a sensible default so zero config works."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

DEFAULT_REGRESSION_MODELS = [
    "linear",
    "ridge",
    "lasso",
    "random_forest",
    "gradient_boosting",
]
SUPPORTED_REGRESSION_MODELS = tuple(DEFAULT_REGRESSION_MODELS)


@dataclass
class Config:
    # --- ingest ---
    sheet: str | int | None = None          # Excel sheet / SQLite table (None = first)
    # --- privacy ---
    anonymize: str = "none"                  # none | hash | drop  (applies to detected personal-identifier columns)
    anonymize_columns: list[str] | None = None  # explicit columns to treat as identifiers (adds to detection)
    # --- clean ---
    drop_duplicates: bool = True
    missing_drop_col_threshold: float = 0.6  # drop columns with more than this share missing
    numeric_impute: str = "median"           # median | mean | none
    categorical_impute: str = "Unknown"      # fill value, or "mode", or "none"
    outlier_method: str = "iqr"              # iqr | zscore | none
    outlier_iqr_k: float = 1.5
    outlier_z: float = 3.0
    clip_outliers: bool = False              # flag by default, never silently alter
    id_unique_ratio: float = 0.95            # text cols this unique are treated as identifiers
    category_max_unique: int = 20            # numeric cols with <= this many values may be categorical
    datetime_min_parse_ratio: float = 0.8    # share of values that must parse to call it a date
    # --- validate ---
    strict_validation: bool = False
    # --- analyze ---
    top_correlations: int = 8
    corr_threshold: float = 0.3
    max_categories_shown: int = 12
    target: str | None = None                # optional column to focus analysis and regression modeling on
    # --- modeling ---
    run_modeling: bool = True                # train regression suite when a numeric target is active
    auto_select_target: bool = False         # if target is None and True, pick a suitable numeric target
    models: list[str] = field(default_factory=lambda: list(DEFAULT_REGRESSION_MODELS))
    test_size: float = 0.2
    cv_folds: int = 5
    random_state: int = 42
    split_strategy: str = "random"           # random | time
    tune_regularization: bool = True         # auto-tune RidgeCV / LassoCV alphas
    ridge_alpha: float = 1.0
    lasso_alpha: float = 0.05
    rf_n_estimators: int = 200
    rf_max_depth: int | None = None
    gb_n_estimators: int = 150
    gb_learning_rate: float = 0.08
    gb_max_depth: int = 3
    exclude_features: list[str] | None = None
    save_best_model: bool = True
    # --- visualize ---
    max_charts_per_type: int = 12
    # --- report ---
    title: str = "Data Analysis Report"
    dark_mode_default: bool = False

    def __post_init__(self) -> None:
        if self.anonymize not in {"none", "hash", "drop"}:
            raise ValueError(f"anonymize must be 'none', 'hash', or 'drop', got {self.anonymize!r}")
        if self.numeric_impute not in {"median", "mean", "none"}:
            raise ValueError(f"numeric_impute must be 'median', 'mean', or 'none', got {self.numeric_impute!r}")
        if self.outlier_method not in {"iqr", "zscore", "none"}:
            raise ValueError(f"outlier_method must be 'iqr', 'zscore', or 'none', got {self.outlier_method!r}")
        if not 0.0 < self.missing_drop_col_threshold <= 1.0:
            raise ValueError("missing_drop_col_threshold must be in (0.0, 1.0]")
        if not 0.05 <= self.test_size <= 0.5:
            raise ValueError("test_size must be in [0.05, 0.5]")
        if self.cv_folds < 2:
            raise ValueError("cv_folds must be >= 2")
        if self.split_strategy not in {"random", "time"}:
            raise ValueError(f"split_strategy must be 'random' or 'time', got {self.split_strategy!r}")
        if self.ridge_alpha <= 0 or self.lasso_alpha <= 0:
            raise ValueError("ridge_alpha and lasso_alpha must be > 0")
        if self.rf_n_estimators < 1 or self.gb_n_estimators < 1:
            raise ValueError("n_estimators must be >= 1")
        if not 0 < self.gb_learning_rate <= 1.0:
            raise ValueError("gb_learning_rate must be in (0, 1.0]")
        invalid_models = set(self.models) - set(SUPPORTED_REGRESSION_MODELS)
        if invalid_models:
            raise ValueError(
                f"Unsupported model(s): {sorted(invalid_models)}. "
                f"Supported: {list(SUPPORTED_REGRESSION_MODELS)}"
            )

    @classmethod
    def load(cls, path: str | Path | None = None, **overrides: Any) -> "Config":
        data: dict[str, Any] = {}
        if path:
            p = Path(path)
            text = p.read_text(encoding="utf-8")
            if p.suffix.lower() in {".yml", ".yaml"}:
                import yaml

                data = yaml.safe_load(text) or {}
            else:
                data = json.loads(text)
        data.update({k: v for k, v in overrides.items() if v is not None})
        valid = {f.name for f in fields(cls)}
        unknown = set(data) - valid
        if unknown:
            raise ValueError(f"Unknown config option(s): {sorted(unknown)}")
        return cls(**data)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
