"""Regression modeling subsystem: features, model registry, training, and prediction."""
from .features import build_feature_specs, build_preprocessor, eligible_regression_targets, select_features
from .predictor import (
    export_model_bytes,
    load_model_bundle,
    predict_all_models,
    predict_batch,
    predict_from_bundle,
    predict_one,
    save_model_bundle,
)
from .registry import MODEL_SPECS, build_estimator
from .trainer import train_regression_suite

__all__ = [
    "MODEL_SPECS",
    "build_estimator",
    "eligible_regression_targets",
    "select_features",
    "build_preprocessor",
    "build_feature_specs",
    "train_regression_suite",
    "predict_one",
    "predict_all_models",
    "predict_batch",
    "save_model_bundle",
    "load_model_bundle",
    "export_model_bytes",
    "predict_from_bundle",
]
