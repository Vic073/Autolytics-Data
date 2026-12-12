"""Regression model registry and estimator factory."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, LassoCV, LinearRegression, Ridge, RidgeCV

from ..config import Config


@dataclass(frozen=True)
class ModelSpec:
    key: str
    name: str
    family: str  # "linear" | "tree"
    description: str


MODEL_SPECS: dict[str, ModelSpec] = {
    "linear": ModelSpec(
        key="linear",
        name="Linear Regression",
        family="linear",
        description="Ordinary least squares baseline. Fast and interpretable; sensitive to multicollinearity.",
    ),
    "ridge": ModelSpec(
        key="ridge",
        name="Ridge Regression (L2)",
        family="linear",
        description="L2-penalised linear model that stabilises correlated predictors.",
    ),
    "lasso": ModelSpec(
        key="lasso",
        name="Lasso Regression (L1)",
        family="linear",
        description="L1-penalised linear model that shrinks weak features to zero for sparse selection.",
    ),
    "random_forest": ModelSpec(
        key="random_forest",
        name="Random Forest",
        family="tree",
        description="Bagged ensemble of decision trees capturing non-linear interactions and thresholds.",
    ),
    "gradient_boosting": ModelSpec(
        key="gradient_boosting",
        name="Gradient Boosting",
        family="tree",
        description="Sequential boosted trees optimising squared error residuals for high tabular accuracy.",
    ),
}


def build_estimator(key: str, cfg: Config, n_train: int) -> tuple[Any, dict[str, Any]]:
    """Construct an estimator instance and metadata dict for a supported regression model key."""
    if key not in MODEL_SPECS:
        raise ValueError(f"Unknown model key {key!r}. Valid keys: {list(MODEL_SPECS)}")

    if key == "linear":
        return LinearRegression(), {"fit_intercept": True}

    if key == "ridge":
        if cfg.tune_regularization and n_train >= 6:
            alphas = (0.01, 0.1, 1.0, 10.0, 100.0)
            return RidgeCV(alphas=alphas), {"alphas": list(alphas), "tuned": True}
        return Ridge(alpha=cfg.ridge_alpha, random_state=cfg.random_state), {"alpha": cfg.ridge_alpha, "tuned": False}

    if key == "lasso":
        if cfg.tune_regularization and n_train >= 10:
            cv_inner = max(2, min(5, n_train // 3))
            return LassoCV(cv=cv_inner, max_iter=5000, random_state=cfg.random_state), {
                "cv": cv_inner,
                "max_iter": 5000,
                "tuned": True,
            }
        return Lasso(alpha=cfg.lasso_alpha, max_iter=5000, random_state=cfg.random_state), {
            "alpha": cfg.lasso_alpha,
            "max_iter": 5000,
            "tuned": False,
        }

    if key == "random_forest":
        min_leaf = 2 if n_train >= 40 else 1
        return (
            RandomForestRegressor(
                n_estimators=cfg.rf_n_estimators,
                max_depth=cfg.rf_max_depth,
                min_samples_leaf=min_leaf,
                random_state=cfg.random_state,
                n_jobs=1,
            ),
            {
                "n_estimators": cfg.rf_n_estimators,
                "max_depth": cfg.rf_max_depth,
                "min_samples_leaf": min_leaf,
            },
        )

    if key == "gradient_boosting":
        subsample = 0.9 if n_train >= 30 else 1.0
        return (
            GradientBoostingRegressor(
                n_estimators=cfg.gb_n_estimators,
                learning_rate=cfg.gb_learning_rate,
                max_depth=cfg.gb_max_depth,
                subsample=subsample,
                random_state=cfg.random_state,
            ),
            {
                "n_estimators": cfg.gb_n_estimators,
                "learning_rate": cfg.gb_learning_rate,
                "max_depth": cfg.gb_max_depth,
                "subsample": subsample,
            },
        )

    raise AssertionError(f"Unhandled model key: {key}")
