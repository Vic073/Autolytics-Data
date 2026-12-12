"""End-to-end orchestration: load -> privacy -> clean -> validate -> analyse -> model -> visualise -> report."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .config import Config
from .modeling.features import eligible_regression_targets
from .modeling.predictor import save_model_bundle
from .modeling.trainer import train_regression_suite
from .reporting.report import render_report
from .reporting.visualize import build_charts
from .schemas import ModelingSummary, PipelineResult
from .stages.analyze import analyze
from .stages.clean import clean
from .stages.ingest import load_data
from .stages.privacy import anonymize, detect_pii
from .stages.validate import validate_data


def run(
    source: Any,
    out_dir: str | Path | None = None,
    config: Config | None = None,
    report: bool = True,
    export: bool = True,
) -> PipelineResult:
    """Run the full pipeline. `source` is a file path or a pandas DataFrame."""
    cfg = config or Config()
    raw, info = load_data(source, cfg.sheet)
    pii = detect_pii(raw)
    for c in cfg.anonymize_columns or []:
        if c in raw.columns:
            pii.setdefault(c, "listed in anonymize_columns")
    if cfg.anonymize != "none" and pii:
        raw = anonymize(raw, list(pii), cfg.anonymize)

    cleaned = clean(raw, cfg)
    if pii:
        verb = {
            "none": "detected, left as is (use --anonymize hash|drop before sharing outputs)",
            "hash": "replaced with irreversible hashes",
            "drop": "dropped",
        }[cfg.anonymize]
        for c, why in pii.items():
            cleaned.add("privacy", f"Possible personal identifier ({why}): {verb}", c)

    validation = validate_data(cleaned, info=info, cfg=cfg)
    an = analyze(cleaned, cfg)
    if pii and cfg.anonymize == "none":
        an.insights.insert(
            1,
            {
                "level": "warning",
                "text": (
                    f"Possible personal identifiers found in {', '.join(map(repr, pii))}. Anonymise "
                    "(--anonymize hash or drop) before sharing the cleaned CSV or report."
                ),
            },
        )

    modeling: ModelingSummary | None = None
    should_model = cfg.run_modeling and (bool(cfg.target) or cfg.auto_select_target)
    if should_model:
        resolved_target = cleaned.renamed.get(cfg.target, cfg.target) if cfg.target else None
        eligible = eligible_regression_targets(cleaned)
        if resolved_target is None and eligible:
            resolved_target = eligible[-1]
        if resolved_target and resolved_target in eligible:
            try:
                modeling = train_regression_suite(cleaned, cfg, target=resolved_target)
                best = modeling.best_model
                if best is not None:
                    cv_note = (
                        f", CV R² = {best.metrics.cv_r2_mean:.3f}"
                        if best.metrics.cv_r2_mean is not None
                        else ""
                    )
                    an.insights.append({
                        "level": "notable",
                        "text": (
                            f"Best regression model for '{modeling.target}': {best.name} "
                            f"(Test R² = {best.metrics.test_r2:.3f}, RMSE = {best.metrics.test_rmse:.4g}{cv_note})."
                        ),
                    })
            except ValueError as exc:
                an.insights.append({"level": "warning", "text": f"Regression modeling skipped: {exc}"})
        elif resolved_target:
            an.insights.append({
                "level": "info",
                "text": (
                    f"Regression modeling skipped: target '{resolved_target}' is not numeric/eligible "
                    f"(eligible numeric targets: {', '.join(eligible[:6]) or 'none'})."
                ),
            })

    light = build_charts(cleaned, an, cfg, "light", modeling=modeling)
    outputs: dict[str, Path] = {}

    if out_dir is not None and (report or export):
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        stem = Path(info.source).stem if info.source != "<DataFrame>" else "data"
        if export:
            outputs["clean_csv"] = out / f"{stem}_clean.csv"
            cleaned.df.to_csv(outputs["clean_csv"], index=False)
            outputs["log_json"] = out / f"{stem}_cleaning_log.json"
            payload: dict[str, Any] = {
                "source": info.source,
                "format": info.fmt,
                "encoding": info.encoding,
                "delimiter": info.delimiter,
                "notes": info.notes,
                "rows_in": cleaned.rows_in,
                "rows_out": cleaned.rows_out,
                "schema": cleaned.schema,
                "renamed_columns": cleaned.renamed,
                "dropped_columns": cleaned.dropped_columns,
                "outliers": {k: {kk: vv for kk, vv in v.items() if kk != "rows"} for k, v in cleaned.outliers.items()},
                "validation": validation.to_dict(),
                "log": cleaned.log,
                "insights": an.insights,
                "config": cfg.to_dict(),
            }
            if modeling is not None:
                payload["modeling"] = modeling.to_dict()
                outputs["model_metrics"] = out / f"{stem}_model_metrics.json"
                outputs["model_metrics"].write_text(
                    json.dumps(modeling.to_dict(), indent=2, default=str),
                    encoding="utf-8",
                )
                if cfg.save_best_model and modeling.best_model is not None:
                    outputs["best_model"] = save_model_bundle(
                        modeling,
                        out / f"{stem}_{modeling.target}_best_model.joblib",
                    )
            outputs["log_json"].write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")

        if report:
            dark = build_charts(cleaned, an, cfg, "dark", modeling=modeling)
            outputs["report"] = render_report(
                cleaned,
                an,
                light,
                dark,
                cfg,
                Path(info.source).name if info.source != "<DataFrame>" else "DataFrame",
                out / f"{stem}_report.html",
                validation=validation,
                modeling=modeling,
            )

    return PipelineResult(
        raw=raw,
        info=info,
        cleaned=cleaned,
        analysis=an,
        charts=light,
        config=cfg,
        outputs=outputs,
        pii=pii,
        validation=validation,
        modeling=modeling,
    )
