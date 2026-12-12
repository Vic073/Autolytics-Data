"""Streamlit sidebar controls for data source, cleaning, and regression modeling."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import streamlit as st

from ..modeling.registry import MODEL_SPECS
from ..sample import make_messy_health_data
from ..stages.ingest import SUPPORTED


@dataclass
class SidebarSelection:
    data: bytes | None
    name: str | None
    path: str | None
    base_cfg_dict: dict
    modeling_cfg_dict: dict


def render_sidebar(cli_path: str | None = None) -> SidebarSelection:
    st.sidebar.title("📊 autolytics")
    st.sidebar.caption("Upload any table. Clean, validate, analyse, visualise, and predict.")

    options = ["Upload a file", "Sample health data"] + (["Preloaded file"] if cli_path else [])
    source = st.sidebar.radio("Data source", options, index=2 if cli_path else 0)

    data: bytes | None = None
    name: str | None = None
    path: str | None = None

    if source == "Upload a file":
        up = st.sidebar.file_uploader("Upload tabular file", type=[s.lstrip(".") for s in SUPPORTED])
        if up is not None:
            data, name = up.getvalue(), up.name
    elif source == "Sample health data":
        name = "sample_health_records.csv"
        data = make_messy_health_data().to_csv(index=False).encode()
    else:
        path, name = cli_path, Path(cli_path).name if cli_path else None

    with st.sidebar.expander("Cleaning & reliability settings", expanded=False):
        title = st.text_input("Report title", f"Analysis of {name}" if name else "Data Analysis Report")
        outlier_method = st.selectbox("Outlier detection", ["iqr", "zscore", "none"])
        numeric_impute = st.selectbox("Fill missing numbers with", ["median", "mean", "none"])
        drop_thr = st.slider("Drop columns missing more than", 0.1, 1.0, 0.6, 0.05)
        anonymize = st.selectbox(
            "Personal identifiers",
            ["none", "hash", "drop"],
            help="Applies to columns that look like names, phones, emails, or national IDs.",
        )
        strict_val = st.checkbox("Strict reliability threshold (70/100)", value=False)
        sheet = st.text_input("Excel sheet / SQLite table (blank = first)")

    with st.sidebar.expander("Regression modeling settings", expanded=False):
        model_keys = list(MODEL_SPECS.keys())
        selected_models = st.multiselect(
            "Models to train",
            options=model_keys,
            default=model_keys,
            format_func=lambda k: MODEL_SPECS[k].name,
        )
        if not selected_models:
            selected_models = model_keys
        test_size = st.slider("Held-out test split", 0.10, 0.40, 0.20, 0.05)
        cv_folds = st.slider("Cross-validation folds", 2, 10, 5, 1)
        split_strategy = st.selectbox("Split strategy", ["random", "time"])
        tune_reg = st.checkbox("Auto-tune Ridge & Lasso alpha (CV)", value=True)
        ridge_alpha = 1.0
        lasso_alpha = 0.05
        if not tune_reg:
            c1, c2 = st.columns(2)
            ridge_alpha = c1.number_input("Ridge alpha", min_value=0.001, value=1.0, format="%.3f")
            lasso_alpha = c2.number_input("Lasso alpha", min_value=0.0001, value=0.05, format="%.4f")
        rf_trees = st.slider("Random Forest trees", 50, 500, 200, 50)
        gb_trees = st.slider("Gradient Boosting trees", 50, 400, 150, 25)
        gb_lr = st.slider("Gradient Boosting learning rate", 0.01, 0.30, 0.08, 0.01)

    base_cfg_dict = dict(
        title=title,
        outlier_method=outlier_method,
        numeric_impute=numeric_impute,
        missing_drop_col_threshold=drop_thr,
        anonymize=anonymize,
        strict_validation=strict_val,
        sheet=(int(sheet) if sheet.isdigit() else sheet) if sheet else None,
        run_modeling=False,
    )
    modeling_cfg_dict = dict(
        models=selected_models,
        test_size=float(test_size),
        cv_folds=int(cv_folds),
        split_strategy=split_strategy,
        tune_regularization=bool(tune_reg),
        ridge_alpha=float(ridge_alpha),
        lasso_alpha=float(lasso_alpha),
        rf_n_estimators=int(rf_trees),
        gb_n_estimators=int(gb_trees),
        gb_learning_rate=float(gb_lr),
    )
    return SidebarSelection(
        data=data,
        name=name,
        path=path,
        base_cfg_dict=base_cfg_dict,
        modeling_cfg_dict=modeling_cfg_dict,
    )
