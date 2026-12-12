"""Visualization and self-contained HTML report rendering."""
from .report import SECTIONS, render_report
from .visualize import (
    THEMES,
    _base,
    build_actual_vs_predicted_chart,
    build_charts,
    build_feature_importance_chart,
    build_model_comparison_chart,
    build_residuals_chart,
)

__all__ = [
    "THEMES",
    "SECTIONS",
    "_base",
    "build_charts",
    "build_model_comparison_chart",
    "build_actual_vs_predicted_chart",
    "build_residuals_chart",
    "build_feature_importance_chart",
    "render_report",
]
