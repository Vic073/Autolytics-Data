import numpy as np
import pandas as pd
import pytest

from autolytics.sample import make_messy_health_data


@pytest.fixture(scope="session")
def messy_health_df():
    return make_messy_health_data()


@pytest.fixture(scope="session")
def regression_df():
    """Mixed-type dataset with linear + non-linear signal, dates, booleans, and missing values."""
    rng = np.random.default_rng(123)
    n = 180
    x1 = rng.normal(10, 3, n)
    x2 = rng.uniform(-4, 4, n)
    cat = rng.choice(["Alpha", "Beta", "Gamma"], n, p=[0.4, 0.35, 0.25])
    flag = rng.choice([True, False], n, p=[0.3, 0.7])
    dates = pd.date_range("2025-01-01", periods=n, freq="D")

    cat_eff = np.where(cat == "Alpha", 5.0, np.where(cat == "Beta", -3.0, 1.0))
    flag_eff = np.where(flag, 4.0, 0.0)
    y = 2.5 * x1 + 1.8 * (x2 ** 2) + cat_eff + flag_eff + rng.normal(0, 1.2, n)

    df = pd.DataFrame({
        "row_id": [f"ID_{i:04d}" for i in range(n)],
        "event_date": dates,
        "x1": x1,
        "x2": x2,
        "x1_collinear": x1 * 1.0 + rng.normal(0, 0.01, n),
        "segment": cat,
        "active": flag,
        "target_val": np.round(y, 3),
    })
    df.loc[5, "x1"] = np.nan
    df.loc[12, "target_val"] = np.nan
    return df
