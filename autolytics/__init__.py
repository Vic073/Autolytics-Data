"""autolytics: reliable data cleaning, validation, analysis, visualization, and regression modeling."""
from .config import Config
from .modeling.predictor import (
    load_model_bundle,
    predict_all_models,
    predict_batch,
    predict_from_bundle,
    predict_one,
    save_model_bundle,
)
from .modeling.trainer import train_regression_suite
from .pipeline import PipelineResult, run
from .reporting.visualize import build_charts
from .schemas import (
    Analysis,
    Chart,
    CleanResult,
    LoadInfo,
    ModelMetrics,
    ModelingSummary,
    ModelResult,
    PredictionResult,
    QualityIssue,
    ValidationReport,
)
from .stages.analyze import analyze
from .stages.clean import clean
from .stages.ingest import load_data
from .stages.validate import validate_data

__version__ = "0.2.0"
__all__ = [
    "Config",
    "run",
    "load_data",
    "clean",
    "validate_data",
    "analyze",
    "build_charts",
    "train_regression_suite",
    "predict_one",
    "predict_all_models",
    "predict_batch",
    "save_model_bundle",
    "load_model_bundle",
    "predict_from_bundle",
    "PipelineResult",
    "LoadInfo",
    "CleanResult",
    "QualityIssue",
    "ValidationReport",
    "Analysis",
    "Chart",
    "ModelMetrics",
    "ModelResult",
    "ModelingSummary",
    "PredictionResult",
]
