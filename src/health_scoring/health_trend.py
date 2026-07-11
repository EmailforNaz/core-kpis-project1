"""
health_trend.py

WHAT IS THIS FILE FOR? (explained simply)
------------------------------------------
Knowing "health is 82 right now" is useful, but knowing "health WAS 95
three hours ago and has been sliding down ever since" is even MORE
useful - it's an early warning that something is going wrong, even
before the score drops into "Degraded" or "Critical" territory.

This file calculates health scores across a whole STRETCH of time
(not just one moment), and figures out if things are trending better,
worse, or holding steady - like a doctor looking at your temperature
chart over the last few hours, not just one single reading.
"""

import pandas as pd

from src.health_scoring.health_calculator import calculate_health_score, score_to_grade


def calculate_health_score_timeseries(
    historical_data: pd.DataFrame,
    kpi_definitions: dict,
    anomaly_data: pd.DataFrame = None,
) -> pd.DataFrame:
    """
    Calculates a health score for EVERY timestamp in the historical
    data (not just the latest moment), so we can plot health over time
    and detect trends.

    historical_data: table with columns timestamp, node_id, kpi_name, value
    anomaly_data: OPTIONAL - the output of AnomalyDetectionEngine.analyze(),
        used to apply the anomaly penalty at each point in time too.

    Returns a table with columns: timestamp, node_id, health_score, health_grade
    """
    # If anomaly data was given, we turn it into a fast-lookup
    # dictionary keyed by (timestamp, node_id, kpi_name) -> severity,
    # so we can quickly find the right penalty for each row below.
    anomaly_lookup = {}
    if anomaly_data is not None:
        for _, row in anomaly_data.iterrows():
            key = (row["timestamp"], row["node_id"], row["kpi_name"])
            anomaly_lookup[key] = row["final_severity"]

    results = []

    # We calculate health score separately for EACH distinct timestamp,
    # since all KPIs measured at that same moment need to be combined
    # together for that moment's score.
    for timestamp, moment_group in historical_data.groupby("timestamp"):
        # Build the (node_id, kpi_name) -> severity dictionary just for
        # THIS moment in time, which is what calculate_health_score expects.
        moment_anomaly_severities = {}
        if anomaly_data is not None:
            for _, row in moment_group.iterrows():
                key = (timestamp, row["node_id"], row["kpi_name"])
                if key in anomaly_lookup:
                    moment_anomaly_severities[(row["node_id"], row["kpi_name"])] = anomaly_lookup[key]

        node_scores = calculate_health_score(
            moment_group, kpi_definitions, anomaly_severities=moment_anomaly_severities
        )

        for _, node_row in node_scores.iterrows():
            results.append({
                "timestamp": timestamp,
                "node_id": node_row["node_id"],
                "health_score": node_row["health_score"],
                "health_grade": node_row["health_grade"],
            })

    return pd.DataFrame(results).sort_values(["node_id", "timestamp"]).reset_index(drop=True)


def calculate_trend(
    health_timeseries: pd.DataFrame,
    node_id: str,
    recent_hours: float = 3.0,
    comparison_hours: float = 3.0,
) -> dict:
    """
    Compares a node's RECENT average health score against the average
    from the period just BEFORE that, to say whether things are getting
    better, worse, or staying about the same.

    Example: recent_hours=3, comparison_hours=3 means:
        "compare the last 3 hours' average health against the 3 hours
         before that" - like comparing this week's test average against
         last week's test average.
    """
    node_data = health_timeseries[health_timeseries["node_id"] == node_id].sort_values("timestamp")

    if node_data.empty:
        return {"trend": "unknown", "recent_average": None, "previous_average": None, "change": None}

    latest_timestamp = node_data["timestamp"].max()
    recent_cutoff = latest_timestamp - pd.Timedelta(hours=recent_hours)
    comparison_cutoff = recent_cutoff - pd.Timedelta(hours=comparison_hours)

    recent_window = node_data[node_data["timestamp"] > recent_cutoff]
    comparison_window = node_data[
        (node_data["timestamp"] > comparison_cutoff) & (node_data["timestamp"] <= recent_cutoff)
    ]

    # We need at least SOME data in both windows to make a fair
    # comparison - otherwise we honestly say we don't know yet.
    if recent_window.empty or comparison_window.empty:
        return {"trend": "unknown", "recent_average": None, "previous_average": None, "change": None}

    recent_average = recent_window["health_score"].mean()
    previous_average = comparison_window["health_score"].mean()
    change = recent_average - previous_average

    # A small, sensible "dead zone" (+/- 2 points) counts as "stable" -
    # otherwise tiny random wobbles would constantly flip-flop between
    # "improving" and "worsening" labels, which would be annoying and
    # not actually meaningful.
    if change > 2:
        trend = "improving"
    elif change < -2:
        trend = "worsening"
    else:
        trend = "stable"

    return {
        "trend": trend,
        "recent_average": round(recent_average, 1),
        "previous_average": round(previous_average, 1),
        "change": round(change, 1),
    }
