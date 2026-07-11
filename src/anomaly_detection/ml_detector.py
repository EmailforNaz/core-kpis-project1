"""
ml_detector.py

WHAT IS THIS FILE FOR? (explained simply)
------------------------------------------
The other two detectors look at ONE KPI at a time. But sometimes,
individual KPIs each look "just a little off" - not enough to trigger
an alarm on their own - but ALL TOGETHER, the combination is actually
a real problem. Imagine: slightly higher latency + slightly lower
throughput + slightly more packet loss, all AT THE SAME TIME. Each one
alone might be "meh," but together, that's a network having a bad day.

This file uses a real Machine Learning model called ISOLATION FOREST
to catch exactly this kind of "weird combination" pattern.

HOW ISOLATION FOREST WORKS (explained like you're in 6th grade):
Imagine a big pile of trading cards, and 999 of them are pretty
similar (common cards), but 1 card is super unique (a rare card).
If you kept randomly splitting the pile in half over and over, the
RARE card would get "isolated" (separated alone) MUCH FASTER than a
common card, because it doesn't match anything else. Isolation Forest
does exactly this trick with our KPI data: numbers that are "rare" /
"weird" get isolated quickly, and get a high anomaly score. Numbers
that are "common" / "normal" take much longer to isolate, and get a
low anomaly score.

We use scikit-learn's ready-made IsolationForest tool to do this - we
don't need to build the algorithm from scratch.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest


def _pivot_to_wide_format(historical_data: pd.DataFrame) -> pd.DataFrame:
    """
    Our data normally looks like this ("long" format - one row per
    single KPI measurement):
        timestamp | node_id | kpi_name | value
    But Isolation Forest needs to look at ALL 15 KPIs TOGETHER for the
    same moment in time, side by side, like this ("wide" format):
        timestamp | node_id | attach_success_rate | erab_drop_rate | ...
    This function reshapes ("pivots") the table from long to wide.
    """
    wide = historical_data.pivot_table(
        index=["timestamp", "node_id"],
        columns="kpi_name",
        values="value",
    ).reset_index()
    return wide


def train_isolation_forest(historical_data: pd.DataFrame, contamination: float = 0.02):
    """
    TRAINS (teaches) an Isolation Forest model using historical KPI
    data, so it learns what "normal combinations of all 15 KPIs" look
    like for this network.

    contamination: our best guess at what FRACTION of all readings are
        anomalies (e.g. 0.02 = we expect about 2% of moments to be
        unusual). This matches the anomaly_probability we used when
        generating our practice data.

    Returns: (trained_model, list_of_kpi_columns_used, wide_format_data)
        We return the wide-format data too, since detect_ml_anomalies()
        will need matching column info to score new data correctly.
    """
    wide_data = _pivot_to_wide_format(historical_data)

    # Figure out which columns are actual KPI value columns (every
    # column except our two "label" columns: timestamp and node_id).
    kpi_columns = [col for col in wide_data.columns if col not in ("timestamp", "node_id")]

    # Some rows might have missing values (a KPI reading gap). We fill
    # those gaps with that column's average, so the model has complete
    # rows to learn from instead of crashing on missing data.
    features = wide_data[kpi_columns].fillna(wide_data[kpi_columns].mean())

    # Build and train the Isolation Forest model.
    # n_estimators=200 means it builds 200 random "splitting trees" and
    # averages their opinions - more trees = more stable, reliable answers.
    # random_state=42 makes results repeatable (same answer every run).
    model = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=42,
    )
    model.fit(features)

    return model, kpi_columns, wide_data


def detect_ml_anomalies(
    historical_data: pd.DataFrame,
    model: IsolationForest = None,
    kpi_columns: list = None,
    contamination: float = 0.02,
    ml_warning_percentile: float = 90,
    ml_critical_percentile: float = 98,
) -> pd.DataFrame:
    """
    Uses (or trains, if not already given) an Isolation Forest model to
    score EVERY moment in time (across all 15 KPIs together) for how
    "weird" it looks, then returns a friendly result table.

    If you already trained a model earlier (recommended for a live
    system - train once, reuse many times), pass it in via `model` and
    `kpi_columns` to skip re-training. Otherwise, this function will
    train a fresh one from the historical_data you give it.

    ml_warning_percentile / ml_critical_percentile: instead of a fixed
        number, we say "the weirdest 10% of moments count as warning,
        the weirdest 2% count as critical" - this adapts automatically
        to each network's own data instead of using a one-size-fits-all
        number.
    """
    if model is None or kpi_columns is None:
        model, kpi_columns, _ = train_isolation_forest(historical_data, contamination)

    wide_data = _pivot_to_wide_format(historical_data)
    features = wide_data[kpi_columns].fillna(wide_data[kpi_columns].mean())

    # model.score_samples gives a raw "how normal is this?" score for
    # every row. LOWER (more negative) scores mean MORE unusual.
    # We flip the sign so that HIGHER numbers mean MORE unusual - this
    # is more intuitive to read ("bigger number = bigger problem").
    raw_scores = model.score_samples(features)
    anomaly_scores = -raw_scores

    wide_data["ml_anomaly_score"] = anomaly_scores

    # Instead of a fixed cutoff number, we use PERCENTILES: "how does
    # this score compare to all the OTHER scores we've seen?" This
    # naturally adapts to each network's own typical noise level.
    warning_cutoff = np.percentile(anomaly_scores, ml_warning_percentile)
    critical_cutoff = np.percentile(anomaly_scores, ml_critical_percentile)

    def label_severity(score):
        if score >= critical_cutoff:
            return "critical"
        elif score >= warning_cutoff:
            return "warning"
        else:
            return "normal"

    wide_data["ml_severity"] = wide_data["ml_anomaly_score"].apply(label_severity)

    # Return just the useful columns: when/where, and the ML verdict.
    return wide_data[["timestamp", "node_id", "ml_anomaly_score", "ml_severity"]]
