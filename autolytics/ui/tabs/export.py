"""Cleaning log & export downloads tab."""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from ...modeling.predictor import export_model_bytes
from ...schemas import ModelingSummary, PipelineResult


def render_export_tab(
    out: dict,
    res: PipelineResult,
    stem: str,
    anonymize: str,
    modeling: ModelingSummary | None = None,
) -> None:
    st.subheader("Cleaning audit log")
    st.dataframe(pd.DataFrame(res.cleaned.log), hide_index=True, width="stretch")

    st.subheader("Download outputs")
    c1, c2, c3 = st.columns(3)
    c1.download_button("Cleaned data (CSV)", out["csv"], f"{stem}_clean.csv", "text/csv")
    c2.download_button("Interactive report (HTML)", out["report"], f"{stem}_report.html", "text/html")
    c3.download_button("Cleaning log (JSON)", out["log"], f"{stem}_cleaning_log.json", "application/json")

    if modeling is not None and modeling.models:
        c4, c5 = st.columns(2)
        c4.download_button(
            "Model metrics (JSON)",
            json.dumps(modeling.to_dict(), indent=2, default=str).encode("utf-8"),
            f"{stem}_{modeling.target}_model_metrics.json",
            "application/json",
        )
        if modeling.best_model is not None:
            c5.download_button(
                f"Best trained model ({modeling.best_model.name})",
                export_model_bytes(summary=modeling),
                f"{stem}_{modeling.target}_{modeling.best_model.key}.joblib",
                "application/octet-stream",
            )

    if res.pii and anonymize == "none":
        st.warning("Downloads still contain possible personal identifiers.")
