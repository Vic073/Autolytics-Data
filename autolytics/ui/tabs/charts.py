"""Charts tab: auto-generated chart gallery and interactive chart builder."""
from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from ...reporting.report import SECTIONS
from ...reporting.visualize import THEMES, _base, build_charts
from ...schemas import BOOLEAN, CATEGORICAL, DATETIME, NUMERIC, ModelingSummary, PipelineResult


def render_charts_tab(
    res: PipelineResult,
    theme: str,
    modeling: ModelingSummary | None = None,
) -> None:
    A, C, df = res.analysis, res.cleaned, res.cleaned.df
    T = THEMES[theme]

    mode = st.radio("View", ["Auto-generated gallery", "Interactive chart builder"], horizontal=True)
    if mode == "Auto-generated gallery":
        charts = build_charts(C, A, res.config, theme, modeling=modeling)
        present = [(k_, n) for k_, n, _ in SECTIONS if any(c.section == k_ for c in charts)]
        pick = st.multiselect("Sections", [n for _, n in present], default=[n for _, n in present])
        for key, nm in present:
            if nm not in pick:
                continue
            st.subheader(nm)
            items = [c for c in charts if c.section == key]
            for i in range(0, len(items), 2):
                row = st.columns(2)
                for col, c in zip(row, items[i : i + 2]):
                    with col:
                        st.markdown(f"**{c.title}**")
                        st.caption(c.caption)
                        st.plotly_chart(c.fig, width="stretch", key=c.id, config={"displaylogo": False})
        return

    # Interactive chart builder
    nums = [c for c, kd in C.schema.items() if kd == NUMERIC]
    cats = [c for c, kd in C.schema.items() if kd in (CATEGORICAL, BOOLEAN)]
    dates = [c for c, kd in C.schema.items() if kd == DATETIME]
    kind = st.radio("Chart", ["Scatter", "Bar (average by group)", "Histogram", "Line over time"], horizontal=True)
    fig = None

    if kind == "Scatter" and len(nums) >= 2:
        a, b = st.columns(2)
        x = a.selectbox("X", nums, 0)
        y = b.selectbox("Y", nums, 1)
        by = st.selectbox("Colour by (optional)", [None] + [c for c in cats if df[c].nunique() <= 8])
        fig = go.Figure()
        groups = [(None, df)] if not by else list(df.groupby(by, observed=True))
        for i, (g, d) in enumerate(groups):
            fig.add_trace(
                go.Scatter(
                    x=d[x],
                    y=d[y],
                    mode="markers",
                    name=str(g) if by else "Rows",
                    marker=dict(
                        color=T["series"][i % len(T["series"])],
                        size=8,
                        opacity=0.8,
                        line=dict(color=T["surface"], width=1.5),
                    ),
                )
            )
        _base(fig, T, height=460, legend=bool(by), x=x, y=y)
    elif kind.startswith("Bar") and nums and cats:
        a, b = st.columns(2)
        g = a.selectbox("Group", cats)
        m = b.selectbox("Measure", nums)
        agg = df.groupby(g, observed=True)[m].mean().sort_values()
        fig = go.Figure(
            go.Bar(
                y=agg.index.astype(str),
                x=agg.values,
                orientation="h",
                marker=dict(color=T["series"][0]),
                marker_cornerradius=4,
            )
        )
        _base(fig, T, height=max(300, 36 * len(agg) + 100), x=f"Mean {m}")
        fig.update_yaxes(showgrid=False, automargin=True)
    elif kind == "Histogram" and nums:
        m = st.selectbox("Measure", nums)
        by = st.selectbox("Split by (optional)", [None] + [c for c in cats if df[c].nunique() <= 4])
        fig = go.Figure()
        groups = [(None, df)] if not by else list(df.groupby(by, observed=True))
        for i, (g, d) in enumerate(groups):
            fig.add_trace(
                go.Histogram(
                    x=d[m],
                    name=str(g) if by else m,
                    opacity=0.75 if by else 1,
                    marker=dict(
                        color=T["series"][i % len(T["series"])],
                        line=dict(color=T["surface"], width=1.5),
                    ),
                )
            )
        fig.update_layout(barmode="overlay")
        _base(fig, T, height=420, legend=bool(by), x=m, y="Count")
    elif kind.startswith("Line") and dates and nums:
        a, b, c3 = st.columns(3)
        dcol = a.selectbox("Date", dates)
        m = b.selectbox("Measure", nums)
        fr = c3.selectbox("Period", ["W", "ME", "D", "YE"], 1)
        s = df[[dcol, m]].dropna().set_index(dcol)[m].resample(fr).mean().dropna()
        if not s.empty:
            fig = go.Figure(
                go.Scatter(
                    x=s.index,
                    y=s.values,
                    mode="lines+markers",
                    line=dict(color=T["series"][0], width=2),
                    marker=dict(size=8),
                )
            )
            _base(fig, T, height=420, y=f"Mean {m}")

    if fig is None:
        st.info("This chart needs columns the data doesn't have (for example two numeric columns, or a date).")
    else:
        st.plotly_chart(fig, width="stretch", key="builder")
