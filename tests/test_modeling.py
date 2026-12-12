import numpy as np
import pandas as pd
import pytest

from autolytics import (
    Config,
    clean,
    load_model_bundle,
    predict_all_models,
    predict_batch,
    predict_from_bundle,
    predict_one,
    save_model_bundle,
    train_regression_suite,
)
from autolytics.modeling.features import eligible_regression_targets

ALL_FIVE = {"linear", "ridge", "lasso", "random_forest", "gradient_boosting"}


def test_all_five_regression_models_train_and_rank(regression_df):
    cleaned = clean(regression_df)
    summary = train_regression_suite(cleaned, Config(target="target_val"))

    assert set(summary.models) == ALL_FIVE
    assert summary.best_model_key in ALL_FIVE
    assert summary.rows_dropped_missing_target == 1
    assert "row_id" in summary.excluded_columns
    assert any("leakage" in w.lower() for w in summary.warnings)

    best = summary.best_model
    assert best is not None
    assert best.metrics.test_r2 > 0.90
    assert best.feature_contributions
    assert len(summary.leaderboard()) == 5


def test_nonlinear_trees_outperform_linear_when_signal_is_curved(regression_df):
    # Exclude collinear proxy of x1 so quadratic x2^2 dominates non-linearity
    cleaned = clean(regression_df)
    summary = train_regression_suite(
        cleaned,
        Config(target="target_val", exclude_features=["x1_collinear"]),
    )
    gb_r2 = summary.models["gradient_boosting"].metrics.test_r2
    rf_r2 = summary.models["random_forest"].metrics.test_r2
    lin_r2 = summary.models["linear"].metrics.test_r2
    assert max(gb_r2, rf_r2) > lin_r2
    assert gb_r2 > 0.85


def test_predict_one_all_batch_and_bundle_roundtrip(tmp_path, regression_df):
    cleaned = clean(regression_df, Config(numeric_impute="none"))
    summary = train_regression_suite(
        cleaned,
        Config(target="target_val", exclude_features=["x1_collinear"]),
    )

    # Single prediction with unseen category & out-of-range numeric
    one = predict_one(
        summary,
        {
            "x1": 50.0,  # out of observed range
            "x2": 2.0,
            "segment": "UnseenSegment",
            "active": True,
            "event_date": "2025-07-01",
        },
    )
    assert np.isfinite(one.predicted_value)
    assert one.lower_bound is not None and one.upper_bound is not None
    assert one.lower_bound < one.predicted_value < one.upper_bound
    assert any("outside" in w.lower() for w in one.warnings)
    assert any("unseen" in w.lower() for w in one.warnings)

    all_preds = predict_all_models(summary, {"x1": 10.0, "x2": 0.0, "segment": "Alpha", "active": False})
    assert len(all_preds) == 5

    # Batch prediction even with missing columns and original mixed column casing
    new_df = pd.DataFrame({
        "X1": [10.0, 12.0, np.nan],
        "x2": [1.0, -2.0, 0.5],
        "Segment": ["Alpha", "NewCat", "Beta"],
    })
    scored, batch_warnings = predict_batch(summary, new_df)
    assert f"predicted_{summary.target}" in scored.columns
    assert len(scored) == 3
    assert np.isfinite(scored[f"predicted_{summary.target}"]).all()
    assert batch_warnings  # missing active / event_date warned

    # Joblib bundle save/load roundtrip
    bundle_path = save_model_bundle(summary, tmp_path / "model.joblib")
    bundle = load_model_bundle(bundle_path)
    scored2, _ = predict_from_bundle(bundle, new_df)
    np.testing.assert_allclose(
        scored[f"predicted_{summary.target}"].to_numpy(),
        scored2[f"predicted_{summary.target}"].to_numpy(),
    )


def test_time_split_and_discrete_numeric_target():
    rng = np.random.default_rng(9)
    n = 90
    df = pd.DataFrame({
        "day": pd.date_range("2025-01-01", periods=n, freq="D"),
        "feature": np.linspace(1, 20, n),
        "rating": np.clip(np.round(1 + np.linspace(0, 4, n) + rng.normal(0, 0.3, n)), 1, 5).astype(int),
    })
    cleaned = clean(df)
    assert "rating" in eligible_regression_targets(cleaned)
    summary = train_regression_suite(
        cleaned,
        Config(target="rating", split_strategy="time", tune_regularization=False),
    )
    assert summary.split_strategy == "time"
    assert summary.best_model is not None
    assert summary.best_model.family == "linear"
    assert summary.best_model.metrics.test_rmse < 0.5
    assert summary.best_model.metrics.test_r2 > 0.3


def test_non_numeric_target_raises():
    df = pd.DataFrame({"a": ["x", "y", "z"] * 10, "b": range(30)})
    cleaned = clean(df)
    with pytest.raises(ValueError, match="not eligible"):
        train_regression_suite(cleaned, Config(target="a"))


def test_messy_health_data_modeling(messy_health_df):
    cleaned = clean(messy_health_df)
    summary = train_regression_suite(cleaned, Config(target="systolic_bp"))
    assert set(summary.models) == ALL_FIVE
    assert summary.rows_dropped_missing_target > 0
    assert summary.best_model is not None
    assert summary.best_model.metrics.test_r2 > 0.2
