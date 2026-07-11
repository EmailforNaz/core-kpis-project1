"""
test_health_scoring.py

WHAT IS THIS FILE FOR? (explained simply)
------------------------------------------
Checks that our health scoring math actually behaves the way a human
would expect:
  - A perfectly healthy KPI should score close to 100
  - A KPI at the critical line should score much lower
  - More important KPIs (higher weight) should influence the overall
    score more than less important ones
  - An anomaly penalty should actually pull the score DOWN

Run with:   python -m pytest tests/
"""

import pandas as pd

from src.health_scoring.kpi_normalizer import normalize_kpi_value
from src.health_scoring.health_calculator import (
    calculate_health_score, calculate_network_wide_score, score_to_grade,
)


SAMPLE_KPI_DEFINITIONS = {
    "attach_success_rate": {
        "display_name": "Attach Success Rate", "unit": "%",
        "direction": "higher_is_better",
        "normal_min": 98.0, "normal_max": 99.9,
        "warning_threshold": 97.0, "critical_threshold": 95.0,
        "weight": 10,
    },
    "erab_drop_rate": {
        "display_name": "E-RAB Drop Rate", "unit": "%",
        "direction": "lower_is_better",
        "normal_min": 0.1, "normal_max": 1.0,
        "warning_threshold": 1.5, "critical_threshold": 2.5,
        "weight": 1,  # deliberately LOW weight for one test below
    },
}


def test_normalize_perfect_value_scores_100():
    """A value at the best possible end of the range should score 100."""
    score = normalize_kpi_value(99.9, SAMPLE_KPI_DEFINITIONS["attach_success_rate"])
    assert score == 100.0


def test_normalize_critical_value_scores_around_40():
    """A value exactly AT the critical threshold should score around 40."""
    score = normalize_kpi_value(95.0, SAMPLE_KPI_DEFINITIONS["attach_success_rate"])
    assert 35 <= score <= 45


def test_normalize_far_past_critical_scores_near_0():
    """A value WAY past critical (much worse) should score close to 0."""
    score = normalize_kpi_value(50.0, SAMPLE_KPI_DEFINITIONS["attach_success_rate"])
    assert score < 10


def test_normalize_lower_is_better_kpi_works_correctly():
    """For a 'lower is better' KPI, a LOW value should score HIGH."""
    good_score = normalize_kpi_value(0.1, SAMPLE_KPI_DEFINITIONS["erab_drop_rate"])
    bad_score = normalize_kpi_value(3.0, SAMPLE_KPI_DEFINITIONS["erab_drop_rate"])
    assert good_score > bad_score
    assert good_score == 100.0


def test_score_to_grade_labels():
    """Sanity check the score-to-label mapping matches our documented ranges."""
    assert score_to_grade(95) == "Excellent"
    assert score_to_grade(80) == "Good"
    assert score_to_grade(60) == "Degraded"
    assert score_to_grade(20) == "Critical"


def test_healthy_node_scores_high():
    """A node with all KPIs at perfectly healthy values should score near 100."""
    data = pd.DataFrame({
        "timestamp": pd.to_datetime(["2026-06-01"] * 2),
        "node_id": ["node_1", "node_1"],
        "kpi_name": ["attach_success_rate", "erab_drop_rate"],
        "value": [99.9, 0.1],  # both perfectly healthy
    })
    result = calculate_health_score(data, SAMPLE_KPI_DEFINITIONS)
    assert result.iloc[0]["health_score"] == 100.0
    assert result.iloc[0]["health_grade"] == "Excellent"


def test_anomaly_penalty_reduces_score():
    """
    Same KPI values, but one run has an anomaly flag attached - the
    flagged run's score should be LOWER than the unflagged run.
    """
    data = pd.DataFrame({
        "timestamp": pd.to_datetime(["2026-06-01"]),
        "node_id": ["node_1"],
        "kpi_name": ["attach_success_rate"],
        "value": [98.5],
    })

    score_without_anomaly = calculate_health_score(data, SAMPLE_KPI_DEFINITIONS)
    score_with_anomaly = calculate_health_score(
        data, SAMPLE_KPI_DEFINITIONS,
        anomaly_severities={("node_1", "attach_success_rate"): "critical"},
    )

    assert score_with_anomaly.iloc[0]["health_score"] < score_without_anomaly.iloc[0]["health_score"]


def test_higher_weight_kpi_influences_score_more():
    """
    We make attach_success_rate (weight 10) BAD and erab_drop_rate
    (weight 1) PERFECT. Since attach_success_rate matters 10x more,
    the overall score should be pulled DOWN close to attach_success_rate's
    own bad score, not sitting near the middle of the two.
    """
    data = pd.DataFrame({
        "timestamp": pd.to_datetime(["2026-06-01"] * 2),
        "node_id": ["node_1", "node_1"],
        "kpi_name": ["attach_success_rate", "erab_drop_rate"],
        "value": [95.0, 0.1],  # attach = critical-ish, drop_rate = perfect
    })
    result = calculate_health_score(data, SAMPLE_KPI_DEFINITIONS)
    overall_score = result.iloc[0]["health_score"]
    # Since attach_success_rate has 10x the weight, overall score should
    # be MUCH closer to attach's own low score than to a 50/50 average.
    assert overall_score < 60


def test_network_wide_score_flags_worst_node():
    """The network-wide summary should correctly identify the weakest node."""
    node_scores = pd.DataFrame({
        "node_id": ["node_1", "node_2", "node_3"],
        "health_score": [95.0, 40.0, 88.0],
        "health_grade": ["Excellent", "Critical", "Good"],
    })
    result = calculate_network_wide_score(node_scores)
    assert result["worst_node"]["node_id"] == "node_2"
