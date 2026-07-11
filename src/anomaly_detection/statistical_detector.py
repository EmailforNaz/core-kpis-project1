"""
statistical_detector.py

WHAT IS THIS FILE FOR? (explained simply)
------------------------------------------
Imagine your friend is USUALLY calm and quiet. One day, they suddenly
start shouting - even if shouting isn't "dangerous" by itself, it's
UNUSUAL for THEM, and you'd want to ask "hey, are you okay?"

This detector works the same way. Instead of checking a fixed number
(like the threshold detector does), it checks: "is this KPI acting
weird COMPARED TO ITS OWN RECENT SELF?" It does this using a classic
statistics idea called a "Z-SCORE."

WHAT IS A Z-SCORE? (super simple explanation)
A Z-score answers: "how many steps away from normal is this number?"
- We calculate the recent AVERAGE (the "usual" value)
- We calculate the recent "wobble amount" (called standard deviation -
  basically, how much the number normally jumps around)
- Z-score = (this new value - recent average) / recent wobble amount
- Z-score of 0 = exactly normal
- Z-score of 3 or more (or -3 or less) = quite unusual, worth a look
- Z-score of 5 or more = very unusual, likely a real problem

This catches "sneaky" problems that stay inside the official safe zone
but are still a big, sudden change - often an EARLY WARNING sign
before a KPI gets bad enough to cross the hard threshold.
"""

import pandas as pd
import numpy as np


def detect_statistical_anomalies(
    historical_data: pd.DataFrame,
    rolling_window: int = 96,     # 96 points = 1 full day at 15-min intervals
    z_score_warning: float = 3.0,
    z_score_critical: float = 5.0,
) -> pd.DataFrame:
    """
    Looks through historical KPI data (many rows over time) and, for
    EVERY reading, calculates how unusual it is compared to the recent
    readings right before it, using a rolling (moving) Z-score.

    historical_data: table with columns timestamp, node_id, kpi_name, value
        - needs to be SORTED by timestamp, and should have plenty of
          history (at least a few days) for the rolling average to make sense.
    rolling_window: how many PAST readings to look at when deciding
        what "normal" currently looks like (default: 96 = 1 day of
        15-minute readings)
    z_score_warning / z_score_critical: how many "wobbles" away from
        normal counts as worrying vs. serious

    Returns: the same table with 2 new columns added:
        - z_score: how many standard deviations away from recent normal
        - stat_severity: "normal", "warning", or "critical"
    """
    # We must process EACH (node, KPI) combination SEPARATELY, because
    # mixing "Attach Success Rate" and "Latency" together in one
    # rolling average would make no sense (they're different units!).
    result_pieces = []

    # groupby splits our big table into small groups: one group per
    # unique combination of node_id and kpi_name.
    for (node_id, kpi_name), group in historical_data.groupby(["node_id", "kpi_name"]):
        # Make sure this group is sorted oldest-to-newest in time.
        group = group.sort_values("timestamp").copy()

        # .rolling(window).mean() computes, for each row, the AVERAGE
        # of the last `rolling_window` readings (not counting itself -
        # we shift by 1 so we don't "cheat" by including the current
        # reading in its own comparison baseline).
        rolling_mean = group["value"].shift(1).rolling(window=rolling_window, min_periods=10).mean()

        # .rolling(window).std() computes the "wobble amount"
        # (standard deviation) of those same past readings.
        rolling_std = group["value"].shift(1).rolling(window=rolling_window, min_periods=10).std()

        # Now calculate the Z-score for every row:
        #   (current value - recent average) / recent wobble amount
        # We guard against dividing by zero (which would happen if a
        # KPI had literally NO variation recently) by replacing 0 with
        # a tiny number instead.
        safe_std = rolling_std.replace(0, np.nan)
        z_scores = (group["value"] - rolling_mean) / safe_std

        group["z_score"] = z_scores

        # Now turn the raw Z-score number into a friendly severity label.
        # We use the ABSOLUTE value (abs) because being unusually HIGH
        # or unusually LOW are both "unusual" - we care about the SIZE
        # of the surprise, not just the direction.
        def label_severity(z):
            if pd.isna(z):
                # Not enough history yet to judge - we simply don't
                # flag anything until we have enough data to trust.
                return "insufficient_data"
            elif abs(z) >= z_score_critical:
                return "critical"
            elif abs(z) >= z_score_warning:
                return "warning"
            else:
                return "normal"

        group["stat_severity"] = group["z_score"].apply(label_severity)

        result_pieces.append(group)

    # Stack all the small per-KPI-per-node pieces back into one big table.
    combined = pd.concat(result_pieces, ignore_index=True)
    return combined.sort_values(["timestamp", "node_id", "kpi_name"]).reset_index(drop=True)
