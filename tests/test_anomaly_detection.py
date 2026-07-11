"""
test_anomaly_detection.py

WHAT IS THIS FILE FOR? (explained simply)
------------------------------------------
Just like tests/test_data_layer.py checks our data layer, this file
checks that our THREE anomaly detectors (and the combined engine) are
actually doing their job correctly:
  - Do OBVIOUS bad readings get flagged as critical?
  - Do OBVIOUSLY fine readings NOT get falsely flagged?
  - Does the combined engine correctly pick the WORST severity out of
    the three detector opinions?

Run with:   python -m pytest tests/
"""

import pandas as pd
import numpy as np
import pytest

from src.anomaly_detection.threshold_detector import check_thresholds
from src.anomaly_detection.statistical_detector import detect_statistical_anomalies
from src.anomaly_detection.anomaly_engine import AnomalyDetectionEngine, _worst_of


# A small, fake rulebook (like a mini kpi_config.yaml) just for testing,
# so our tests don't depend on the real config file changing later.
SAMPLE_KPI_DEFINITIONS = {
    "attach_success_rate": {
        "display_name": "Attach Success Rate",
        "unit": "%",
        "direction": "higher_is_better",
        "normal_min": 98.0, "normal_max": 99.9,
        "warning_threshold": 97.0, "critical_threshold": 95.0,
        "weight": 10,
    },
    "erab_drop_rate": {
        "display_name": "E-RAB Drop Rate",
        "unit": "%",
        "direction": "lower_is_better",
        "normal_min": 0.1, "normal_max": 1.0,
        "warning_threshold": 1.5, "critical_threshold": 2.5,
        "weight": 9,
    },
}


def test_threshold_detector_flags_critical_low_value():
    """A 'higher is better' KPI that falls WAY below critical should be flagged critical."""
    data = pd.DataFrame({
        "timestamp": pd.to_datetime(["2026-06-01 00:00:00"]),
        "node_id": ["node_1"],
        "kpi_name": ["attach_success_rate"],
        "value": [90.0],  # well below critical_threshold of 95.0
    })
    result = check_thresholds(data, SAMPLE_KPI_DEFINITIONS)
    assert result.iloc[0]["severity"] == "critical"


def test_threshold_detector_flags_critical_high_value_for_lower_is_better():
    """A 'lower is better' KPI that rises WAY above critical should be flagged critical."""
    data = pd.DataFrame({
        "timestamp": pd.to_datetime(["2026-06-01 00:00:00"]),
        "node_id": ["node_1"],
        "kpi_name": ["erab_drop_rate"],
        "value": [5.0],  # well above critical_threshold of 2.5
    })
    result = check_thresholds(data, SAMPLE_KPI_DEFINITIONS)
    assert result.iloc[0]["severity"] == "critical"


def test_threshold_detector_leaves_normal_value_alone():
    """A value comfortably inside the normal range should be labeled 'normal'."""
    data = pd.DataFrame({
        "timestamp": pd.to_datetime(["2026-06-01 00:00:00"]),
        "node_id": ["node_1"],
        "kpi_name": ["attach_success_rate"],
        "value": [99.0],  # solidly healthy
    })
    result = check_thresholds(data, SAMPLE_KPI_DEFINITIONS)
    assert result.iloc[0]["severity"] == "normal"


def test_statistical_detector_flags_sudden_spike():
    """
    We build 100 perfectly steady readings (value=99.0 every time), then
    add ONE sudden spike far away from that. The Z-score detector should
    catch the spike as unusual, since it's wildly different from the
    steady pattern right before it.
    """
    timestamps = pd.date_range("2026-06-01", periods=101, freq="15min")
    # Realistic steady data always has TINY natural noise (real KPIs are
    # never perfectly identical every time) - a rolling std of exactly
    # zero is an unrealistic edge case, so we add tiny noise here.
    rng = np.random.default_rng(0)
    steady_values = list(99.0 + rng.normal(0, 0.05, size=100))
    values = steady_values + [50.0]  # last point is a huge, sudden drop

    data = pd.DataFrame({
        "timestamp": timestamps,
        "node_id": ["node_1"] * 101,
        "kpi_name": ["attach_success_rate"] * 101,
        "value": values,
    })

    result = detect_statistical_anomalies(data, rolling_window=50)
    last_row_severity = result.iloc[-1]["stat_severity"]
    assert last_row_severity in ("warning", "critical")


def test_worst_of_picks_the_most_severe():
    """Simple sanity check on our severity-combining helper function."""
    assert _worst_of("normal", "warning", "normal") == "warning"
    assert _worst_of("normal", "warning", "critical") == "critical"
    assert _worst_of("normal", "normal", "normal") == "normal"


def test_engine_combines_detectors_and_reason_matches_final_severity():
    """
    End-to-end check: feed the full engine a small dataset with one
    obviously bad reading, and confirm:
      1. It ends up labeled 'critical' overall
      2. The reason text is NOT a "within healthy range" message
         (this guards against the bug we found and fixed earlier)
    """
    # Build 100 steady, healthy readings, then one clearly critical one.
    timestamps = pd.date_range("2026-06-01", periods=100, freq="15min")
    rows = []
    for ts in timestamps:
        rows.append({"timestamp": ts, "node_id": "node_1", "kpi_name": "attach_success_rate", "value": 99.0})
    # Add one final, obviously critical reading.
    rows.append({
        "timestamp": timestamps[-1] + pd.Timedelta(minutes=15),
        "node_id": "node_1", "kpi_name": "attach_success_rate", "value": 80.0,
    })
    data = pd.DataFrame(rows)

    engine = AnomalyDetectionEngine(kpi_definitions=SAMPLE_KPI_DEFINITIONS)
    results = engine.analyze(data)

    last_row = results.iloc[-1]
    assert last_row["final_severity"] == "critical"
    # The reason must NOT claim "within the healthy range" while the
    # final severity is critical - that would be the bug we fixed.
    assert "within the healthy range" not in last_row["reason"]
