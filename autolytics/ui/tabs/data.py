"""Data & Schema tab: schema table, missingness/imputation details, and outlier filter."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from ...schemas import PipelineResult


def render_data_tab(res: PipelineResult) -> None:
    C = res.cleaned
    df = C.df
    inv = {v: k for k, v in C.renamed.items()}

    st.caption("Cleaned dataset schema and quality summary:")
    st.dataframe(
        pd.DataFrame({
            "column": list(C.schema),
            "original_name": [inv.get(c, c) for c in C.schema],
            "type": list(C.schema.values()),
            "missing (raw)": [C.missing_before.get(c, 0) for c in C.schema],
            "imputed": [len(C.imputed_rows.get(c, [])) for c in C.schema],
            "outliers": [C.outliers.get(c, {}).get("count", 0) for c in C.schema],
        }),
        hide_index=True,
        width="stretch",
    )
    flagged = sorted({r for v in C.outliers.values() for r in v["rows"]})
    only = st.toggle(f"Show only rows with flagged outliers ({len(flagged)})") if flagged else False
    st.dataframe(df.loc[flagged] if only else df, width="stretch")
