"""Regression Lab tab: model training, leaderboard, diagnostics, live & batch prediction."""
from __future__ import annotations

import datetime as dt
import json
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from ...modeling.features import eligible_regression_targets, select_features
from ...modeling.predictor import (
    export_model_bytes,
    predict_all_models,
    predict_batch,
    predict_one,
)
from ...modeling.registry import MODEL_SPECS
from ...reporting.visualize import (
    build_actual_vs_predicted_chart,
    build_feature_importance_chart,
    build_model_comparison_chart,
    build_residuals_chart,
)
from ...schemas import BOOLEAN, CATEGORICAL, DATETIME, ModelingSummary, PipelineResult
from ...stages.ingest import SUPPORTED, load_data
from ..state import train_models_cached


def _render_leaderboard(summary: ModelingSummary) -> None:
    best = summary.best_model
    if best is None:
        st.warning("No models were trained.")
        return

    m = best.metrics
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Best model", best.name)
    c2.metric("Test R²", f"{m.test_r2:.3f}")
    c3.metric("CV R² (mean)", f"{m.cv_r2_mean:.3f}" if m.cv_r2_mean is not None else "n/a")
    c4.metric("Test RMSE", f"{m.test_rmse:.4g}")
    c5.metric("Test MAE", f"{m.test_mae:.4g}")

    for w in summary.warnings:
        st.warning(w)
    if summary.excluded_columns:
        excluded_txt = ", ".join(f"{col} ({why})" for col, why in summary.excluded_columns.items())
        st.caption(f"Excluded columns: {excluded_txt}")

    board = pd.DataFrame(summary.leaderboard())
    display = board.rename(
        columns={
            "model": "Model",
            "family": "Family",
            "cv_r2_mean": "CV R²",
            "cv_r2_std": "CV Std",
            "test_r2": "Test R²",
            "test_rmse": "RMSE",
            "test_mae": "MAE",
            "test_mape": "MAPE %",
            "train_r2": "Train R²",
            "overfit_gap": "Overfit Gap",
            "fit_time_s": "Fit Time (s)",
            "is_best": "Best",
        }
    )[["Model", "Family", "CV R²", "CV Std", "Test R²", "RMSE", "MAE", "MAPE %", "Train R²", "Overfit Gap", "Fit Time (s)", "Best"]]
    st.dataframe(display, hide_index=True, width="stretch")


def _render_diagnostics(summary: ModelingSummary, theme: str) -> None:
    st.subheader("Model comparison & error diagnostics")
    st.plotly_chart(build_model_comparison_chart(summary, theme), width="stretch", key="reg_cmp")

    keys = [r["key"] for r in summary.leaderboard()]
    chosen_key = st.selectbox(
        "Inspect model diagnostics",
        options=keys,
        index=0,
        format_func=lambda k: f"{summary.models[k].name}" + (" (Best)" if k == summary.best_model_key else ""),
    )
    model = summary.models[chosen_key]
    for w in model.warnings:
        st.info(w)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Actual vs. predicted (held-out test set)**")
        st.plotly_chart(
            build_actual_vs_predicted_chart(model, summary.target, theme),
            width="stretch",
            key=f"avp_{chosen_key}",
        )
    with c2:
        st.markdown("**Residuals vs. predicted**")
        st.plotly_chart(
            build_residuals_chart(model, summary.target, theme),
            width="stretch",
            key=f"res_{chosen_key}",
        )

    if model.feature_contributions:
        col_left, col_right = st.columns([3, 2])
        with col_left:
            st.markdown("**Feature influence / coefficients**")
            st.plotly_chart(
                build_feature_importance_chart(model, summary.target, theme),
                width="stretch",
                key=f"imp_{chosen_key}",
            )
        with col_right:
            st.markdown("**Top drivers**")
            drv = pd.DataFrame([
                {
                    "Feature": fc.feature,
                    "Share %": round(fc.importance * 100, 1),
                    "Direction": fc.direction,
                    "Raw coef / weight": fc.raw_value,
                }
                for fc in model.feature_contributions[:15]
            ])
            st.dataframe(drv, hide_index=True, width="stretch")

    st.caption(f"Model hyperparameters: `{json.dumps(model.hyperparams)}`")


def _render_live_predictor(summary: ModelingSummary) -> None:
    st.subheader(f"Predict `{summary.target}` for a new scenario")
    st.caption("Adjust any feature below and run predictions across all trained models at once.")

    with st.form("live_predict_form"):
        inputs: dict[str, Any] = {}
        specs = summary.feature_specs
        ncols = 3 if len(specs) >= 6 else 2 if len(specs) >= 2 else 1
        cols = st.columns(ncols)

        for idx, spec in enumerate(specs):
            container = cols[idx % ncols]
            if spec.kind == "numeric":
                label = spec.name
                help_txt = None
                if spec.numeric_min is not None and spec.numeric_max is not None:
                    help_txt = f"Observed range: {spec.numeric_min:g} to {spec.numeric_max:g}"
                if spec.is_integer:
                    inputs[spec.name] = container.number_input(
                        label,
                        value=int(spec.default_value or 0),
                        step=1,
                        help=help_txt,
                        key=f"pred_in_{summary.target}_{spec.name}",
                    )
                else:
                    inputs[spec.name] = container.number_input(
                        label,
                        value=float(spec.default_value or 0.0),
                        format="%.3f",
                        help=help_txt,
                        key=f"pred_in_{summary.target}_{spec.name}",
                    )
            elif spec.kind == BOOLEAN:
                default_idx = 0 if spec.default_value else 1
                choice = container.selectbox(
                    spec.name,
                    options=["True", "False"],
                    index=default_idx,
                    key=f"pred_in_{summary.target}_{spec.name}",
                )
                inputs[spec.name] = choice == "True"
            elif spec.kind == DATETIME:
                try:
                    default_d = dt.date.fromisoformat(str(spec.default_value))
                except Exception:
                    default_d = dt.date(2025, 1, 1)
                picked_d = container.date_input(
                    spec.name,
                    value=default_d,
                    key=f"pred_in_{summary.target}_{spec.name}",
                )
                inputs[spec.name] = picked_d.isoformat()
            else:
                opts = spec.categories or ["Unknown"]
                inputs[spec.name] = container.selectbox(
                    spec.name,
                    options=opts,
                    index=0,
                    key=f"pred_in_{summary.target}_{spec.name}",
                )

        submitted = st.form_submit_button("Predict value", type="primary")

    best_pred = predict_one(summary, inputs)
    all_preds = predict_all_models(summary, inputs)
    if submitted:
        st.caption("Prediction updated with your scenario inputs.")

    m1, m2 = st.columns([2, 3])
    with m1:
        interval_txt = (
            f"95% approx. interval: [{best_pred.lower_bound:,.3g}, {best_pred.upper_bound:,.3g}]"
            if best_pred.lower_bound is not None and best_pred.upper_bound is not None
            else None
        )
        st.metric(
            label=f"Predicted {summary.target} ({best_pred.model_name})",
            value=f"{best_pred.predicted_value:,.4g}",
            delta=interval_txt,
        )
        for w in best_pred.warnings:
            st.warning(w)
    with m2:
        cmp_df = pd.DataFrame([
            {
                "Model": p.model_name,
                f"Predicted {summary.target}": p.predicted_value,
                "95% Interval Low": p.lower_bound,
                "95% Interval High": p.upper_bound,
                "Best": p.model_key == summary.best_model_key,
            }
            for p in all_preds
        ])
        st.dataframe(cmp_df, hide_index=True, width="stretch")


def _render_batch_predictor(summary: ModelingSummary, stem: str) -> None:
    st.subheader(f"Batch prediction on new data (`{summary.target}`)")
    st.caption("Upload a CSV, Excel, JSON, or Parquet file with feature columns; missing/extra columns are handled safely.")

    keys = [r["key"] for r in summary.leaderboard()]
    c1, c2 = st.columns([2, 1])
    model_choice = c2.selectbox(
        "Model for batch scoring",
        options=keys,
        index=0,
        format_func=lambda k: summary.models[k].name,
        key="batch_model_select",
    )
    up = c1.file_uploader(
        "Upload dataset to predict",
        type=[s.lstrip(".") for s in SUPPORTED],
        key="batch_predict_upload",
    )
    if up is not None:
        try:
            with tempfile.TemporaryDirectory() as td:
                tmp_path = Path(td) / Path(up.name).name
                tmp_path.write_bytes(up.getvalue())
                df_new, _ = load_data(tmp_path)
            scored, warnings = predict_batch(summary, df_new, model_key=model_choice)
            for w in warnings:
                st.warning(w)
            st.success(f"Generated {len(scored):,} predictions using {summary.models[model_choice].name}.")
            st.dataframe(scored.head(100), width="stretch")
            st.download_button(
                "Download predictions (CSV)",
                scored.to_csv(index=False).encode("utf-8"),
                file_name=f"{stem}_predictions_{summary.target}.csv",
                mime="text/csv",
            )
        except Exception as exc:
            st.error(f"Batch prediction failed: {exc}")


def render_modeling_tab(
    res: PipelineResult,
    data_sig: str,
    base_cfg_dict: dict,
    modeling_cfg_dict: dict,
    sidebar_target: str | None,
    theme: str,
    stem: str,
) -> ModelingSummary | None:
    eligible = eligible_regression_targets(res.cleaned)
    if not eligible:
        st.warning(
            "No eligible numeric target columns were found in this dataset for regression modeling "
            "(regression requires a non-constant numeric column with at least 10 values)."
        )
        return None

    default_idx = eligible.index(sidebar_target) if sidebar_target in eligible else len(eligible) - 1
    c_target, c_feats = st.columns([1, 2])
    active_target = c_target.selectbox(
        "Numeric target to predict",
        options=eligible,
        index=default_idx,
        key="modeling_target_select",
    )

    candidate_features, _ = select_features(res.cleaned, active_target)
    if not candidate_features:
        st.warning(f"No predictive feature columns remain when targeting '{active_target}'.")
        return None

    selected_features = c_feats.multiselect(
        "Predictor features (uncheck any leaky or unwanted column)",
        options=candidate_features,
        default=candidate_features,
        key=f"modeling_features_{active_target}",
    )
    if not selected_features:
        st.warning("Select at least one predictor feature to train regression models.")
        return None

    excluded = [f for f in candidate_features if f not in selected_features]
    full_cfg = {**base_cfg_dict, **modeling_cfg_dict, "target": active_target, "exclude_features": excluded}

    try:
        summary = train_models_cached(
            res.cleaned,
            data_sig,
            json.dumps(full_cfg, sort_keys=True),
            active_target,
        )
    except Exception as exc:
        st.error(f"Could not train regression models for '{active_target}': {exc}")
        return None

    _render_leaderboard(summary)
    st.divider()
    _render_diagnostics(summary, theme)
    st.divider()
    _render_live_predictor(summary)
    st.divider()
    _render_batch_predictor(summary, stem)

    if summary.best_model is not None:
        st.download_button(
            f"Download best trained model ({summary.best_model.name} .joblib)",
            export_model_bytes(summary),
            file_name=f"{stem}_{summary.target}_{summary.best_model.key}.joblib",
            mime="application/octet-stream",
            key="modeling_tab_download_joblib",
        )
    return summary
