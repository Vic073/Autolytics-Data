"""Streamlit caching and theme helpers."""
from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path

import streamlit as st

from ..config import Config
from ..modeling.trainer import train_regression_suite
from ..pipeline import run
from ..schemas import CleanResult, ModelingSummary


def get_theme() -> str:
    try:
        return "dark" if st.context.theme.type == "dark" else "light"
    except Exception:
        return "light"


def data_signature(data: bytes | None, name: str | None, path: str | None) -> str:
    if data is not None:
        return f"bytes:{name}:{hashlib.sha256(data).hexdigest()[:16]}"
    if path is not None:
        p = Path(path)
        mtime = p.stat().st_mtime if p.exists() else 0
        return f"path:{path}:{mtime}"
    return "none"


@st.cache_data(show_spinner="Running data pipeline...")
def run_cached_pipeline(data: bytes | None, name: str, path: str | None, cfg_json: str) -> dict:
    """Run and cache the full pipeline (for EDA, downloads, and HTML report)."""
    cfg = Config(**json.loads(cfg_json))
    with tempfile.TemporaryDirectory() as d:
        if data is not None:
            src = Path(d) / Path(name).name
            src.write_bytes(data)
        else:
            src = Path(path)  # type: ignore[arg-type]
        res = run(src, Path(d) / "out", cfg, report=True, export=True)
        payload = {
            "res": res,
            "report": res.outputs["report"].read_bytes(),
            "csv": res.outputs["clean_csv"].read_bytes(),
            "log": res.outputs["log_json"].read_bytes(),
            "model_metrics": res.outputs["model_metrics"].read_bytes() if "model_metrics" in res.outputs else None,
            "best_model": res.outputs["best_model"].read_bytes() if "best_model" in res.outputs else None,
        }
        return payload


@st.cache_data(show_spinner="Training regression models...")
def train_models_cached(
    _cleaned: CleanResult,
    sig: str,
    cfg_json: str,
    target: str,
) -> ModelingSummary:
    """Cache regression model training independently from data ingestion/cleaning."""
    cfg = Config(**json.loads(cfg_json))
    return train_regression_suite(_cleaned, cfg, target=target)
