"""
degradation_predictor.py

WHAT IS THIS FILE FOR? (explained simply)
------------------------------------------
The forecaster.py model gives us raw predicted NUMBERS (e.g. "we think
Attach Success Rate on node_2 will be 94.2% in 4 hours"). But a busy
NOC engineer doesn't want to mentally compare 50 raw numbers against
thresholds themselves - they want a plain sentence: "Heads up, Attach
Success Rate on node_2 is predicted to hit WARNING level in about 4
hours."

This file takes the forecaster's raw predictions and turns them into
exactly that kind of clear, actionable alert list, by reusing the SAME
threshold rules from Phase 2's threshold_detector.py - so a "predicted
warning" always means the exact same thing as a "current warning."
"""

import pandas as pd

from src.prediction.forecaster import KPIForecaster
from src.anomaly_detection.threshold_detector import check_thresholds


def predict_degradation(
    historical_data: pd.DataFrame,
    kpi_definitions: dict,
    forecaster: KPIForecaster = None,
    interval_minutes: int = 15,
) -> pd.DataFrame:
    """
    The main function of Phase 4. Trains (or reuses) a forecaster,
    predicts every KPI's future value at each horizon, and evaluates
    those predictions against our warning/critical thresholds.

    forecaster: OPTIONAL - pass in an already-trained KPIForecaster to
        skip retraining (recommended for a live system: train
        periodically, e.g. nightly, then reuse for many predictions
        throughout the day).

    Returns a table with columns:
        node_id, kpi_name, horizon_hours, predicted_value,
        predicted_severity, predicted_reason
    Sorted so the most urgent, soonest problems appear first.
    """
    if forecaster is None:
        forecaster = KPIForecaster(interval_minutes=interval_minutes)
        forecaster.train(historical_data)

    predictions = forecaster.predict_all()

    if predictions.empty:
        # Not enough history anywhere to make any predictions yet -
        # return an empty, correctly-shaped table instead of crashing.
        return pd.DataFrame(columns=[
            "node_id", "kpi_name", "horizon_hours", "predicted_value",
            "predicted_severity", "predicted_reason",
        ])

    # To reuse check_thresholds() (built for Phase 2), we need to give
    # it a table shaped like: timestamp, node_id, kpi_name, value.
    # The exact timestamp doesn't matter for a threshold check (only
    # the value does), so we just need SOME placeholder timestamp.
    predictions_for_threshold_check = predictions.rename(columns={"predicted_value": "value"})
    predictions_for_threshold_check["timestamp"] = pd.Timestamp.now()

    checked = check_thresholds(predictions_for_threshold_check, kpi_definitions)

    # Tidy up: rename back to prediction-specific column names, so it's
    # crystal clear these are PREDICTED (not currently measured) values.
    result = checked.rename(columns={
        "value": "predicted_value",
        "severity": "predicted_severity",
        "reason": "predicted_reason",
    })[["node_id", "kpi_name", "horizon_hours", "predicted_value", "predicted_severity", "predicted_reason"]]

    # Sort so the most urgent (critical, soonest) predictions appear
    # first - exactly what a busy engineer wants to see at the top.
    severity_rank = {"critical": 2, "warning": 1, "normal": 0, "unknown": 0}
    result["_severity_rank"] = result["predicted_severity"].map(severity_rank).fillna(0)
    result = result.sort_values(
        ["_severity_rank", "horizon_hours"], ascending=[False, True]
    ).drop(columns=["_severity_rank"]).reset_index(drop=True)

    return result


def summarize_predicted_alerts(predicted_results: pd.DataFrame) -> pd.DataFrame:
    """
    Filters the full prediction table down to just the ones actually
    worth alerting on (warning or critical), and adds a friendly,
    ready-to-display message string for each one - useful for feeding
    straight into a dashboard or notification system.
    """
    alerts = predicted_results[predicted_results["predicted_severity"].isin(["warning", "critical"])].copy()

    if alerts.empty:
        # Nothing to alert on right now - still return a table with the
        # SAME columns (including alert_message) so any code using this
        # result doesn't crash just because there happen to be zero
        # alerts. An empty, correctly-shaped table is much safer than
        # one that's missing a column other code expects to find.
        alerts["alert_message"] = pd.Series(dtype="object")
        return alerts

    def build_message(row):
        return (
            f"[{row['predicted_severity'].upper()}] In ~{row['horizon_hours']}h, "
            f"{row['kpi_name']} on {row['node_id']} is predicted to reach "
            f"{row['predicted_value']} ({row['predicted_reason']})"
        )

    alerts["alert_message"] = alerts.apply(build_message, axis=1)
    return alerts
