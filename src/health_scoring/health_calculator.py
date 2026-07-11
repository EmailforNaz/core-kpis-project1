"""
health_calculator.py

WHAT IS THIS FILE FOR? (explained simply)
------------------------------------------
This is where we turn "15 separate KPI numbers" into "ONE single
number a busy manager can glance at" - like a school report card
turning 15 individual subject grades into one overall GPA.

We do this in a few steps:
  1. Convert every KPI's raw value into a 0-100 "goodness score"
     (using kpi_normalizer.py)
  2. Combine those 15 scores using WEIGHTS (some KPIs matter more -
     e.g. "Core Node Availability" matters more than "Throughput")
  3. Apply an ANOMALY PENALTY - if Phase 2's anomaly engine already
     said "this KPI is acting weird right now," we dock a bit of extra
     score, because a KPI that's numerically okay-ish BUT also behaving
     strangely is more worrying than one that's calmly steady.
  4. Turn the final number into an easy label like "Excellent" or
     "Critical" so nobody has to guess what "62" actually means.
"""

import pandas as pd

from src.health_scoring.kpi_normalizer import normalize_kpi_value


# How much extra we subtract from a KPI's contribution if the anomaly
# engine (Phase 2) already flagged it as weird at this exact moment.
# These are "percentage points knocked off that KPI's own 0-100 score"
# - not knocked off the final overall score directly.
_ANOMALY_PENALTY = {
    "critical": 25,   # anomaly engine says CRITICAL -> big penalty
    "warning": 10,    # anomaly engine says WARNING -> smaller penalty
    "normal": 0,       # anomaly engine says NORMAL -> no penalty
    "insufficient_data": 0,
    "unknown": 0,
}


# The friendly labels a manager actually understands, mapped from
# score RANGES. These ranges are a common, simple convention.
def score_to_grade(score: float) -> str:
    """Turns a 0-100 health score into a plain-English grade label."""
    if score >= 90:
        return "Excellent"
    elif score >= 75:
        return "Good"
    elif score >= 50:
        return "Degraded"
    else:
        return "Critical"


def calculate_health_score(
    latest_readings: pd.DataFrame,
    kpi_definitions: dict,
    anomaly_severities: dict = None,
) -> pd.DataFrame:
    """
    Calculates a weighted 0-100 health score for EACH node, based on
    its latest KPI readings.

    latest_readings: table with columns timestamp, node_id, kpi_name, value
        (one row per KPI per node - typically the newest reading of each)
    kpi_definitions: the "kpis" section of kpi_config.yaml (has the
        normal ranges, thresholds, and weight for each KPI)
    anomaly_severities: OPTIONAL dictionary like
        {("node_1", "attach_success_rate"): "critical", ...}
        - if given, we apply the anomaly penalty described above.
        If not given, we simply skip the penalty step (score based on
        raw values only).

    Returns a table with one row PER NODE:
        node_id, health_score (0-100), health_grade, kpi_breakdown
    (kpi_breakdown is a nested dictionary showing each KPI's own score,
     so a curious engineer can see exactly WHY the overall score is
     what it is - full transparency, not a "black box" number.)
    """
    if anomaly_severities is None:
        anomaly_severities = {}

    node_results = []

    # We process one node at a time, since each node gets its own
    # independent health score.
    for node_id, node_group in latest_readings.groupby("node_id"):
        weighted_score_sum = 0.0
        total_weight = 0.0
        kpi_breakdown = {}

        for _, row in node_group.iterrows():
            kpi_name = row["kpi_name"]
            value = row["value"]

            if kpi_name not in kpi_definitions:
                # Skip KPIs we don't have rules for (avoids crashing on
                # unexpected/unknown KPI names).
                continue

            kpi_settings = kpi_definitions[kpi_name]
            weight = kpi_settings.get("weight", 1)

            # Step 1: get this KPI's own 0-100 goodness score.
            raw_score = normalize_kpi_value(value, kpi_settings)

            # Step 2: apply the anomaly penalty, if this KPI was
            # flagged as weird by the Phase 2 anomaly engine.
            anomaly_severity = anomaly_severities.get((node_id, kpi_name), "normal")
            penalty = _ANOMALY_PENALTY.get(anomaly_severity, 0)
            final_kpi_score = max(raw_score - penalty, 0.0)

            kpi_breakdown[kpi_name] = {
                "display_name": kpi_settings.get("display_name", kpi_name),
                "value": value,
                "raw_score": round(raw_score, 1),
                "anomaly_severity": anomaly_severity,
                "penalty_applied": penalty,
                "final_score": round(final_kpi_score, 1),
                "weight": weight,
            }

            # Step 3: add this KPI's WEIGHTED contribution to the total.
            # A KPI with weight=10 counts twice as much as one with
            # weight=5 in the final average - like a final exam counting
            # more than a pop quiz toward your grade.
            weighted_score_sum += final_kpi_score * weight
            total_weight += weight

        # The overall node health score is the WEIGHTED AVERAGE of all
        # its KPI scores (protects against a divide-by-zero if somehow
        # no valid KPIs were found for this node).
        overall_score = weighted_score_sum / total_weight if total_weight > 0 else 0.0

        node_results.append({
            "node_id": node_id,
            "health_score": round(overall_score, 1),
            "health_grade": score_to_grade(overall_score),
            "kpi_breakdown": kpi_breakdown,
        })

    return pd.DataFrame(node_results)


def calculate_network_wide_score(node_health_scores: pd.DataFrame) -> dict:
    """
    Takes the per-node health scores and rolls them up into ONE single
    "how is the whole network doing right now?" number - useful for a
    top-of-dashboard summary tile.

    We use a simple, honest approach: the network score is the AVERAGE
    of all node scores, but we also report the WORST node, since one
    very sick node hiding inside a good average is exactly the kind of
    thing a NOC manager needs to know about immediately.
    """
    if node_health_scores.empty:
        return {"network_health_score": 0.0, "network_health_grade": "Unknown", "worst_node": None}

    average_score = node_health_scores["health_score"].mean()
    worst_row = node_health_scores.loc[node_health_scores["health_score"].idxmin()]

    return {
        "network_health_score": round(average_score, 1),
        "network_health_grade": score_to_grade(average_score),
        "worst_node": {
            "node_id": worst_row["node_id"],
            "health_score": worst_row["health_score"],
            "health_grade": worst_row["health_grade"],
        },
    }
