"""
test_prediction.py

WHAT IS THIS FILE FOR? (explained simply)
------------------------------------------
Checks that our prediction engine (Phase 4) actually works:
  - Feature engineering produces the expected "clue" columns
  - The forecaster can train and produce a prediction
  - A clearly worsening trend gets correctly predicted to keep
    worsening, and gets flagged as a degradation alert
  - A perfectly steady, healthy KPI does NOT get falsely flagged

Run with:   python -m pytest tests/
Note: this test trains small real models, so it takes a few seconds
longer to run than the other test files - that's expected.
"""

import numpy as np
import pandas as pd

from src.prediction.feature_engineering import build_features_for_series, FEATURE_COLUMNS
from src.prediction.forecaster import KPIForecaster
from src.prediction.degradation_predictor import predict_degradation, summarize_predicted_alerts


SAMPLE_KPI_DEFINITIONS = {
    "attach_success_rate": {
        "display_name": "Attach Success Rate", "unit": "%",
        "direction": "higher_is_better",
        "normal_min": 98.0, "normal_max": 99.9,
        "warning_threshold": 97.0, "critical_threshold": 95.0,
        "weight": 10,
    }
}


def _make_steady_series(num_points=300, node_id="node_1", kpi_name="attach_success_rate", seed=0):
    rng = np.random.default_rng(seed)
    timestamps = pd.date_range("2026-06-01", periods=num_points, freq="15min")
    values = 99.0 + rng.normal(0, 0.05, size=num_points)
    return pd.DataFrame({
        "timestamp": timestamps, "node_id": node_id, "kpi_name": kpi_name, "value": values,
    })


def _make_declining_series(num_points=300, node_id="node_1", kpi_name="attach_success_rate", seed=0):
    rng = np.random.default_rng(seed)
    timestamps = pd.date_range("2026-06-01", periods=num_points, freq="15min")
    # Healthy for most of history, then a clear declining tail.
    steady_part = 99.0 + rng.normal(0, 0.05, size=num_points - 40)
    declining_tail = np.linspace(99.0, 90.0, 40)
    values = np.concatenate([steady_part, declining_tail])
    return pd.DataFrame({
        "timestamp": timestamps, "node_id": node_id, "kpi_name": kpi_name, "value": values,
    })


def test_feature_engineering_produces_expected_columns():
    """Every expected 'clue' column should be present after feature building."""
    data = _make_steady_series()
    featured = build_features_for_series(data, interval_minutes=15)
    for column in FEATURE_COLUMNS:
        assert column in featured.columns


def test_feature_engineering_lag_matches_actual_past_value():
    """lag_15min at row N should exactly equal the raw value at row N-1."""
    data = _make_steady_series()
    featured = build_features_for_series(data, interval_minutes=15)
    # Row 10's lag_15min should match row 9's actual value.
    assert featured.iloc[10]["lag_15min"] == data.iloc[9]["value"]


def test_forecaster_trains_and_predicts_something():
    """After training on enough history, we should get back a real number, not None."""
    data = _make_steady_series(num_points=300)
    forecaster = KPIForecaster(interval_minutes=15, horizons_hours=[1])
    forecaster.train(data, min_rows_required=200)

    prediction = forecaster.predict_latest("node_1", "attach_success_rate", horizon_hours=1)
    assert prediction is not None
    # For a steady ~99% KPI, the prediction should be somewhere in a
    # sensible ballpark (not some wild, nonsensical number).
    assert 90 <= prediction <= 105


def test_forecaster_skips_series_with_too_little_history():
    """If we don't have enough history, no model should be trained (honest, no false confidence)."""
    tiny_data = _make_steady_series(num_points=20)
    forecaster = KPIForecaster(interval_minutes=15, horizons_hours=[1])
    forecaster.train(tiny_data, min_rows_required=200)

    prediction = forecaster.predict_latest("node_1", "attach_success_rate", horizon_hours=1)
    assert prediction is None


def test_degradation_predictor_flags_clear_declining_trend():
    """A KPI clearly trending toward critical should be predicted and flagged as an alert."""
    data = _make_declining_series()
    forecaster = KPIForecaster(interval_minutes=15, horizons_hours=[1, 4])
    forecaster.train(data, min_rows_required=200)

    results = predict_degradation(data, SAMPLE_KPI_DEFINITIONS, forecaster=forecaster)
    alerts = summarize_predicted_alerts(results)

    assert len(alerts) > 0
    assert "alert_message" in alerts.columns
    assert all(alerts["predicted_severity"].isin(["warning", "critical"]))


def test_degradation_predictor_does_not_falsely_flag_steady_healthy_kpi():
    """A perfectly steady, healthy KPI should NOT generate any false alerts."""
    data = _make_steady_series(num_points=300)
    forecaster = KPIForecaster(interval_minutes=15, horizons_hours=[1, 4])
    forecaster.train(data, min_rows_required=200)

    results = predict_degradation(data, SAMPLE_KPI_DEFINITIONS, forecaster=forecaster)
    alerts = summarize_predicted_alerts(results)

    assert len(alerts) == 0
    # Even with zero alerts, the alert_message column must still exist
    # (this guards against the exact bug we found and fixed earlier).
    assert "alert_message" in alerts.columns
