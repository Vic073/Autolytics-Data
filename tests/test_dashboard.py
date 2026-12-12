from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_dashboard_sample_data_modeling_and_prediction():
    dashboard_path = Path(__file__).resolve().parents[1] / "autolytics" / "dashboard.py"
    at = AppTest.from_file(str(dashboard_path), default_timeout=45)
    at.run()
    assert not at.exception

    # Switch sidebar radio to "Sample health data"
    at.sidebar.radio[0].set_value("Sample health data").run()
    assert not at.exception
    assert len(at.metric) >= 7

    # Select systolic_bp in the Predictive Modeling tab and verify predictions render cleanly
    target_box = at.selectbox(key="modeling_target_select")
    assert "systolic_bp" in target_box.options
    target_box.set_value("systolic_bp").run()
    assert not at.exception
    assert any("Predicted systolic_bp" in m.label for m in at.metric)

    # Submit the What-If live prediction form
    at.button[0].click().run()
    assert not at.exception
