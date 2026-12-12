"""Data reliability & readiness checks across ingestion, cleaning, and modeling."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import Config
from ..schemas import (
    CATEGORICAL,
    CONSTANT,
    NUMERIC,
    CleanResult,
    LoadInfo,
    QualityIssue,
    ValidationReport,
)


def validate_data(res: CleanResult, info: LoadInfo | None = None, cfg: Config | None = None) -> ValidationReport:
    """Assess dataset reliability and return a scored ValidationReport."""
    cfg = cfg or Config()
    df = res.df
    issues: list[QualityIssue] = []
    score = 100.0

    def add(severity: str, code: str, message: str, column: str | None = None,
            metric: float | int | None = None, penalty: float = 0.0) -> None:
        nonlocal score
        issues.append(QualityIssue(severity=severity, code=code, message=message, column=column, metric=metric))
        score -= penalty

    if info and info.bad_lines_skipped > 0:
        add(
            "warning",
            "MALFORMED_ROWS",
            f"Ingestion skipped {info.bad_lines_skipped} malformed CSV row(s).",
            metric=info.bad_lines_skipped,
            penalty=min(10.0, 2.0 * info.bad_lines_skipped),
        )

    if res.rows_out < 15:
        add(
            "warning",
            "TINY_DATASET",
            f"Only {res.rows_out} rows available; statistical tests and regression splits have high variance.",
            metric=res.rows_out,
            penalty=15.0,
        )
    elif res.rows_out < 50:
        add(
            "info",
            "SMALL_SAMPLE",
            f"Dataset has {res.rows_out} rows; cross-validation and model metrics should be treated as exploratory.",
            metric=res.rows_out,
            penalty=5.0,
        )

    dups = next((e["count"] for e in res.log if e.get("action", "").startswith("Removed exact")), 0) or 0
    if res.rows_in > 0 and dups / res.rows_in > 0.10:
        pct = round(100 * dups / res.rows_in, 1)
        add(
            "warning",
            "HIGH_DUPLICATES",
            f"{dups} exact duplicate row(s) ({pct}% of raw input) were removed.",
            metric=pct,
            penalty=6.0,
        )

    if res.dropped_columns:
        add(
            "warning",
            "DROPPED_SPARSE_COLUMNS",
            f"Dropped {len(res.dropped_columns)} column(s) exceeding missingness threshold: {', '.join(res.dropped_columns)}.",
            metric=len(res.dropped_columns),
            penalty=min(10.0, 3.0 * len(res.dropped_columns)),
        )

    for col, lost in res.coerced_missing.items():
        if col in df.columns and res.rows_out > 0:
            ratio = lost / max(res.rows_in, 1)
            if ratio > 0.02:
                add(
                    "warning",
                    "TYPE_COERCION_LOSS",
                    f"Column '{col}' lost {lost} unparseable value(s) ({ratio:.1%}) during type conversion.",
                    column=col,
                    metric=lost,
                    penalty=min(8.0, ratio * 40.0),
                )

    for col, miss in res.missing_before.items():
        if col in df.columns and res.rows_in > 0:
            ratio = miss / res.rows_in
            if ratio > 0.25:
                add(
                    "warning",
                    "HIGH_MISSINGNESS",
                    f"Column '{col}' had {ratio:.0%} missing values before cleaning.",
                    column=col,
                    metric=round(ratio * 100, 1),
                    penalty=5.0,
                )

    constants = [c for c, k in res.schema.items() if k == CONSTANT]
    if constants:
        add(
            "info",
            "CONSTANT_COLUMNS",
            f"Constant or empty column(s) carry zero variance: {', '.join(constants)}.",
            metric=len(constants),
            penalty=2.0,
        )

    for col, od in res.outliers.items():
        if res.rows_out > 0 and od["count"] / res.rows_out > 0.10:
            pct = round(100 * od["count"] / res.rows_out, 1)
            add(
                "info",
                "HEAVY_OUTLIERS",
                f"Column '{col}' has {od['count']} flagged outliers ({pct}% of rows).",
                column=col,
                metric=pct,
                penalty=2.0,
            )

    nums = [c for c, k in res.schema.items() if k == NUMERIC]
    if len(nums) >= 2:
        corr = df[nums].corr(method="pearson").abs()
        collinear = []
        for i, a in enumerate(nums):
            for b in nums[i + 1 :]:
                val = corr.loc[a, b]
                if pd.notna(val) and val >= 0.92:
                    collinear.append(f"{a} & {b} (r={val:.2f})")
        if collinear:
            add(
                "info",
                "MULTICOLLINEARITY",
                f"High multicollinearity detected ({'; '.join(collinear[:3])}); Ridge/Lasso or tree models are preferred over OLS.",
                metric=len(collinear),
                penalty=2.0,
            )

    high_card = [c for c, k in res.schema.items() if k == CATEGORICAL and df[c].nunique() > 25]
    if high_card:
        add(
            "info",
            "HIGH_CARDINALITY_CATEGORY",
            f"High-cardinality categorical column(s) ({', '.join(high_card)}); rare levels will be grouped in modeling.",
            metric=len(high_card),
        )

    score = float(max(0.0, min(100.0, round(score, 1))))
    passed = score >= (70.0 if cfg.strict_validation else 40.0) and not any(i.severity == "error" for i in issues)

    summary = {
        "rows_in": res.rows_in,
        "rows_out": res.rows_out,
        "columns_kept": len(df.columns),
        "columns_dropped": len(res.dropped_columns),
        "warnings": sum(1 for i in issues if i.severity == "warning"),
        "errors": sum(1 for i in issues if i.severity == "error"),
    }
    return ValidationReport(score=score, passed=passed, issues=issues, summary=summary)
