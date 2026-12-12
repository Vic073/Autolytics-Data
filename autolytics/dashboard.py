"""Streamlit dashboard entrypoint.

Launch with `autolytics dashboard` or `streamlit run autolytics/dashboard.py`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

from autolytics.ui.sidebar import render_sidebar
from autolytics.ui.state import data_signature, get_theme, run_cached_pipeline
from autolytics.ui.tabs.charts import render_charts_tab
from autolytics.ui.tabs.data import render_data_tab
from autolytics.ui.tabs.export import render_export_tab
from autolytics.ui.tabs.modeling import render_modeling_tab
from autolytics.ui.tabs.overview import render_overview_tab

st.set_page_config(page_title="autolytics", page_icon="📊", layout="wide")
CLI_PATH = sys.argv[1] if len(sys.argv) > 1 else None

sel = render_sidebar(CLI_PATH)

if sel.data is None and sel.path is None:
    st.title("autolytics")
    st.write(
        "Upload a CSV, Excel, JSON, Parquet, SQLite, XML, or HTML table in the sidebar, "
        "or pick **Sample health data** to explore cleaning, validation, visual analytics, and regression prediction."
    )
    st.stop()

assert sel.name is not None
sig = data_signature(sel.data, sel.name, sel.path)

try:
    base_out = run_cached_pipeline(sel.data, sel.name, sel.path, json.dumps(sel.base_cfg_dict, sort_keys=True))
except Exception as exc:
    st.error(f"Could not process this file: {exc}")
    st.stop()

cols = list(base_out["res"].cleaned.df.columns)
target = st.sidebar.selectbox("Focus on a target column (optional)", [None] + cols)

active_cfg = {**sel.base_cfg_dict, **sel.modeling_cfg_dict, "target": target, "run_modeling": bool(target)}
out = (
    base_out
    if not target
    else run_cached_pipeline(sel.data, sel.name, sel.path, json.dumps(active_cfg, sort_keys=True))
)
res = out["res"]
A = res.analysis
theme = get_theme()

st.title(sel.base_cfg_dict["title"])
st.caption(f"{sel.name} · {res.info.fmt}" + (f" · {res.info.encoding}" if res.info.encoding else ""))
for note in res.info.notes:
    st.info(note)
if res.pii and sel.base_cfg_dict["anonymize"] == "none":
    st.warning(
        f"Possible personal identifiers in {list(res.pii)}. Set 'Personal identifiers' to hash or drop "
        "in Settings before sharing downloads."
    )

o = A.overview
k = st.columns(7)
k[0].metric("Rows", f"{o['rows']:,}", f"{o['rows'] - o['rows_in']:+d} cleaned" if o["rows"] != o["rows_in"] else None)
k[1].metric("Columns", o["columns"])
k[2].metric("Numeric", o["kinds"].get("numeric", 0))
k[3].metric("Categorical", o["kinds"].get("categorical", 0) + o["kinds"].get("boolean", 0))
k[4].metric("Missing (raw)", f"{o['missing_cells_before']:,}")
k[5].metric("Outliers", f"{o['total_outliers']:,}")
k[6].metric("Reliability", f"{res.validation.score:.0f}/100" if res.validation else "—")

tabs = st.tabs([
    "Insights & Quality",
    "Predictive Modeling",
    "Charts & Builder",
    "Data & Schema",
    "Log & Downloads",
])

stem = Path(sel.name).stem

with tabs[0]:
    render_overview_tab(res, target)

with tabs[1]:
    active_modeling = render_modeling_tab(
        res=res,
        data_sig=sig,
        base_cfg_dict=sel.base_cfg_dict,
        modeling_cfg_dict=sel.modeling_cfg_dict,
        sidebar_target=target,
        theme=theme,
        stem=stem,
    )

with tabs[2]:
    render_charts_tab(res, theme, modeling=active_modeling or res.modeling)

with tabs[3]:
    render_data_tab(res)

with tabs[4]:
    render_export_tab(
        out=out,
        res=res,
        stem=stem,
        anonymize=sel.base_cfg_dict["anonymize"],
        modeling=active_modeling or res.modeling,
    )
