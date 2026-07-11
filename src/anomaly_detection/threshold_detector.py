"""
threshold_detector.py

WHAT IS THIS FILE FOR? (explained simply)
------------------------------------------
This is the SIMPLEST kind of anomaly detector - like a thermometer
that beeps if your temperature goes above 38°C (fever) or above 40°C
(dangerous fever). We already wrote down "safe zones" for every KPI in
kpi_config.yaml (warning_threshold, critical_threshold). This file's
job is just to CHECK each new KPI reading against those numbers and
say "this is fine", "this is a WARNING", or "this is CRITICAL".

Why do we need this if we're building fancier ML models later?
Because threshold checks are:
  - Instant (no waiting for a model to "learn" anything)
  - 100% explainable ("value 94.2 is below the 95.0 critical line" -
    any engineer immediately understands WHY it fired)
  - A safety net - even if a fancier ML model has a bug, this simple
    check will still catch the obvious, serious problems.
"""

import pandas as pd


def check_thresholds(latest_readings: pd.DataFrame, kpi_definitions: dict) -> pd.DataFrame:
    """
    Takes the latest KPI readings (one row per node+KPI) and checks each
    one against its configured warning/critical thresholds.

    latest_readings: a table with columns timestamp, node_id, kpi_name, value
        (this is exactly what fetch_latest_kpi_snapshot() gives us)
    kpi_definitions: the "kpis" section of kpi_config.yaml (a dictionary
        of rules for each of our 15 KPIs)

    Returns: the SAME table, but with 3 new columns added:
        - severity: "normal", "warning", or "critical"
        - reason: a plain-English sentence explaining WHY
        - direction: whether the KPI counts "higher is better" or not
          (useful later for the health scoring and prediction code)
    """
    # We will build up 3 new lists, one entry per row, then attach them
    # to the table at the end as new columns.
    severities = []
    reasons = []
    directions = []

    # We go row by row (each row = one KPI reading from one node).
    for _, row in latest_readings.iterrows():
        kpi_name = row["kpi_name"]
        value = row["value"]

        # Look up this KPI's rules from our config rulebook.
        # If we don't recognize the KPI name (a typo, or a KPI not in
        # our list of 15), we mark it "unknown" instead of crashing.
        if kpi_name not in kpi_definitions:
            severities.append("unknown")
            reasons.append(f"KPI '{kpi_name}' is not defined in kpi_config.yaml")
            directions.append("unknown")
            continue

        rules = kpi_definitions[kpi_name]
        direction = rules["direction"]
        warning_threshold = rules["warning_threshold"]
        critical_threshold = rules["critical_threshold"]
        display_name = rules.get("display_name", kpi_name)
        unit = rules.get("unit", "")

        directions.append(direction)

        # The CHECK LOGIC DIFFERS depending on direction:
        #
        # For "higher_is_better" KPIs (like Success Rate), being BAD
        # means the value fell BELOW the threshold.
        #   Example: Attach Success Rate = 94% is bad because it's
        #   below the critical_threshold of 95%.
        #
        # For "lower_is_better" KPIs (like Drop Rate), being BAD means
        # the value rose ABOVE the threshold.
        #   Example: E-RAB Drop Rate = 3% is bad because it's above
        #   the critical_threshold of 2.5%.
        if direction == "higher_is_better":
            if value <= critical_threshold:
                severities.append("critical")
                reasons.append(
                    f"{display_name} is {value}{unit}, at or below the critical "
                    f"line of {critical_threshold}{unit}"
                )
            elif value <= warning_threshold:
                severities.append("warning")
                reasons.append(
                    f"{display_name} is {value}{unit}, at or below the warning "
                    f"line of {warning_threshold}{unit}"
                )
            else:
                severities.append("normal")
                reasons.append(f"{display_name} is {value}{unit}, within the healthy range")

        else:  # direction == "lower_is_better"
            if value >= critical_threshold:
                severities.append("critical")
                reasons.append(
                    f"{display_name} is {value}{unit}, at or above the critical "
                    f"line of {critical_threshold}{unit}"
                )
            elif value >= warning_threshold:
                severities.append("warning")
                reasons.append(
                    f"{display_name} is {value}{unit}, at or above the warning "
                    f"line of {warning_threshold}{unit}"
                )
            else:
                severities.append("normal")
                reasons.append(f"{display_name} is {value}{unit}, within the healthy range")

    # Attach our 3 new columns onto a COPY of the original table (we
    # copy it so we never accidentally change the caller's original data).
    result = latest_readings.copy()
    result["severity"] = severities
    result["reason"] = reasons
    result["direction"] = directions
    return result
