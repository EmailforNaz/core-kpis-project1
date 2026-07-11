"""
anomaly_engine.py

WHAT IS THIS FILE FOR? (explained simply)
------------------------------------------
We built THREE different anomaly detectors:
  1. threshold_detector.py   - "did it cross a hard safety line?"
  2. statistical_detector.py - "is it acting weird for ITSELF?"
  3. ml_detector.py           - "is this COMBINATION of KPIs weird?"

Each one is good at catching different kinds of problems. This file is
the "engine" that runs all three and COMBINES their opinions into one
final, easy-to-use anomaly report - like a doctor combining a
thermometer reading, a blood test, and an X-ray into one diagnosis
instead of giving you three separate confusing reports.

RULE FOR COMBINING: we use "WORST WINS." If ANY of the three detectors
says "critical," the final answer is "critical" - because in a real
network, we'd rather get a false alarm sometimes than MISS a real
problem. This is a common, safety-first approach in monitoring systems.
"""

import pandas as pd

from src.anomaly_detection.threshold_detector import check_thresholds
from src.anomaly_detection.statistical_detector import detect_statistical_anomalies
from src.anomaly_detection.ml_detector import detect_ml_anomalies, train_isolation_forest


# We rank severities so we can easily compare "which is worse."
# Bigger number = more serious.
_SEVERITY_RANK = {
    "normal": 0,
    "insufficient_data": 0,
    "unknown": 0,
    "warning": 1,
    "critical": 2,
}


def _worst_of(*severities) -> str:
    """
    Given several severity labels (like "normal", "warning", "critical"),
    returns whichever one is the MOST SERIOUS. This is our "safety
    first" combining rule.
    """
    return max(severities, key=lambda s: _SEVERITY_RANK.get(s, 0))


class AnomalyDetectionEngine:
    """
    This class ties all three detectors together. We make it a CLASS
    (instead of just loose functions) because the ML model needs to be
    TRAINED ONCE and then REUSED many times - a class is a clean way to
    hold onto that trained model between uses, instead of retraining it
    from scratch every single time we check for new anomalies (which
    would be slow and wasteful).
    """

    def __init__(self, kpi_definitions: dict):
        # kpi_definitions is the "kpis" section from kpi_config.yaml -
        # we need it for the threshold checks.
        self.kpi_definitions = kpi_definitions

        # These start empty and get filled in once we train the ML model.
        self.ml_model = None
        self.ml_kpi_columns = None

    def train(self, historical_data: pd.DataFrame, contamination: float = 0.02):
        """
        Trains the ML (Isolation Forest) part of the engine using a
        chunk of historical data. Should be run ONCE (e.g. nightly, or
        whenever you have a fresh batch of trustworthy historical data)
        - not on every single new reading, since training takes more
        time than just checking new data against an already-trained model.
        """
        self.ml_model, self.ml_kpi_columns, _ = train_isolation_forest(
            historical_data, contamination=contamination
        )

    def analyze(self, historical_data: pd.DataFrame) -> pd.DataFrame:
        """
        Runs ALL THREE detectors on the given data and returns one
        combined, easy-to-read anomaly report.

        historical_data: needs enough history (several days) for the
            statistical detector's rolling window and the ML model to
            work well - not just a single latest reading.

        Returns a table with columns:
            timestamp, node_id, kpi_name, value,
            threshold_severity, stat_severity, ml_severity,
            final_severity, reason
        """
        # ---- Detector 1: Threshold check ----
        # This detector expects one row per (node, kpi) - but here we
        # want to check EVERY historical row, not just the latest, so
        # we simply feed it the whole table (it works fine either way,
        # since it just checks each row independently).
        threshold_results = check_thresholds(historical_data, self.kpi_definitions)
        threshold_results = threshold_results.rename(
            columns={"severity": "threshold_severity", "reason": "threshold_reason"}
        )

        # ---- Detector 2: Statistical (Z-score) check ----
        stat_results = detect_statistical_anomalies(historical_data)

        # ---- Detector 3: ML (Isolation Forest) check ----
        # If we haven't trained a model yet, train one now using this
        # same data (convenient for a quick first run/demo).
        if self.ml_model is None:
            self.train(historical_data)

        ml_results = detect_ml_anomalies(
            historical_data,
            model=self.ml_model,
            kpi_columns=self.ml_kpi_columns,
        )

        # ---- Combine all three results into one table ----
        # We merge on the shared columns (timestamp, node_id, and for
        # the per-KPI detectors, kpi_name too) so every row lines up
        # with the correct measurement.
        combined = threshold_results.merge(
            stat_results[["timestamp", "node_id", "kpi_name", "z_score", "stat_severity"]],
            on=["timestamp", "node_id", "kpi_name"],
            how="left",
        )

        # The ML result is per (timestamp, node) - NOT per individual
        # KPI, since it looks at all KPIs together. So we attach the
        # SAME ml_severity to every KPI row that shares that
        # timestamp+node (every KPI at that moment shares one combined
        # "network mood" score).
        combined = combined.merge(
            ml_results[["timestamp", "node_id", "ml_anomaly_score", "ml_severity"]],
            on=["timestamp", "node_id"],
            how="left",
        )

        # ---- Work out the FINAL severity: worst of the three opinions ----
        combined["final_severity"] = combined.apply(
            lambda row: _worst_of(
                row["threshold_severity"],
                row["stat_severity"] if pd.notna(row["stat_severity"]) else "normal",
                row["ml_severity"] if pd.notna(row["ml_severity"]) else "normal",
            ),
            axis=1,
        )

        # ---- Build ONE combined "reason" that is always accurate ----
        # Important bug we're avoiding here: if the STAT or ML detector
        # is the one that triggered "critical" (not the threshold
        # detector), we must NOT just show the threshold detector's
        # text (which might say "within healthy range" - technically
        # true for THAT detector, but misleading as the overall reason).
        # Instead, we gather a reason from EVERY detector that agrees
        # with the final severity, so the explanation is always honest
        # about WHY this row was flagged.
        def build_reason(row):
            reasons = []

            # Only include a detector's explanation if THAT detector's
            # own severity matches the overall final severity - this
            # way we never show a "calm" explanation for a "critical" row.
            if row["threshold_severity"] == row["final_severity"]:
                reasons.append(row["threshold_reason"])

            if pd.notna(row["stat_severity"]) and row["stat_severity"] == row["final_severity"]:
                z = row["z_score"]
                reasons.append(
                    f"statistically unusual for this KPI (z-score of {z:.2f}, "
                    f"meaning it is {abs(z):.1f} standard deviations from its recent normal)"
                )

            if pd.notna(row["ml_severity"]) and row["ml_severity"] == row["final_severity"]:
                reasons.append(
                    "the overall combination of all 15 KPIs at this moment "
                    "looks unusual to the machine learning model"
                )

            if not reasons:
                # Nothing matched (shouldn't normally happen, but we
                # cover it anyway so we never leave a blank reason).
                return "No specific detector flagged this as the worst-case reason."

            # Join multiple reasons with "AND ALSO" style separation.
            return " | ALSO: ".join(reasons)

        combined["reason"] = combined.apply(build_reason, axis=1)

        # Drop the now-redundant raw threshold_reason column (its
        # useful content has been folded into the combined "reason").
        combined = combined.drop(columns=["threshold_reason"])

        return combined


def summarize_anomalies(analyzed_data: pd.DataFrame) -> pd.DataFrame:
    """
    Takes the big detailed anomaly table and gives a short, readable
    summary: for each KPI+node, how many warning/critical moments
    happened, and what the WORST one looked like. Useful for a quick
    "what should I actually pay attention to?" view.
    """
    problem_rows = analyzed_data[analyzed_data["final_severity"].isin(["warning", "critical"])]

    if problem_rows.empty:
        return pd.DataFrame(columns=[
            "node_id", "kpi_name", "warning_count", "critical_count",
            "worst_severity", "worst_reason", "worst_timestamp",
        ])

    summary_rows = []
    for (node_id, kpi_name), group in problem_rows.groupby(["node_id", "kpi_name"]):
        warning_count = (group["final_severity"] == "warning").sum()
        critical_count = (group["final_severity"] == "critical").sum()

        # Find the single worst moment (critical beats warning; among
        # ties, we just take the most recent one).
        worst_severity = "critical" if critical_count > 0 else "warning"
        worst_rows = group[group["final_severity"] == worst_severity]
        worst_moment = worst_rows.sort_values("timestamp").iloc[-1]

        summary_rows.append({
            "node_id": node_id,
            "kpi_name": kpi_name,
            "warning_count": int(warning_count),
            "critical_count": int(critical_count),
            "worst_severity": worst_severity,
            "worst_reason": worst_moment["reason"],
            "worst_timestamp": worst_moment["timestamp"],
        })

    return pd.DataFrame(summary_rows).sort_values(
        ["critical_count", "warning_count"], ascending=False
    ).reset_index(drop=True)
