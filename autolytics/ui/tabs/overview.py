"""Overview tab: insights, data reliability gate, and target statistical ranking."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from ...schemas import PipelineResult


def render_overview_tab(res: PipelineResult, target: str | None) -> None:
    A = res.analysis
    for i in A.insights:
        {"info": st.info, "notable": st.success, "warning": st.warning}[i["level"]](i["text"], icon=None)

    if res.validation is not None:
        v = res.validation
        badge = "Passed" if v.passed else "Needs review"
        with st.expander(f"Data reliability check — {v.score:.0f}/100 ({badge})", expanded=not v.passed):
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Reliability score", f"{v.score:.0f}/100")
            c2.metric("Warnings", v.summary.get("warnings", 0))
            c3.metric("Columns dropped", v.summary.get("columns_dropped", 0))
            c4.metric("Rows retained", f"{v.summary.get('rows_out', 0):,}")
            if v.issues:
                st.dataframe(
                    pd.DataFrame([issue.to_dict() for issue in v.issues]),
                    hide_index=True,
                    width="stretch",
                )
            else:
                st.success("All automated data reliability checks passed with no warnings.")

    if A.target_ranking and target:
        st.subheader(f"Statistical relationship strength with {target}")
        st.dataframe(pd.DataFrame(A.target_ranking), hide_index=True, width="stretch")
