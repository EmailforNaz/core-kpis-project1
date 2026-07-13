"""
feature_engineering.py

WHAT IS THIS FILE FOR? (explained simply)
------------------------------------------
A machine learning model can't just "look" at a KPI value and magically
know the future. We have to hand it useful CLUES (called "features")
that help it guess what comes next - kind of like how YOU can guess
tomorrow's weather better if you know today's weather, yesterday's
weather, and what season it is, instead of just a single random number.

For each KPI reading, we build clues like:
  - What was this KPI 15 minutes ago? 1 hour ago? 1 day ago?
    ("lag features" - lag means "how far back in time we're looking")
  - Has it been trending up or down over the last hour?
  - What time of day is it? (busier hours behave differently)
  - What day of the week is it? (weekdays vs weekends can differ)

These clues become the INPUT to our prediction model. The model then
learns patterns like: "when the last hour trended down AND it's
9am on a Monday, the value 1 hour from now tends to be even lower."
"""

import numpy as np
import pandas as pd


def build_features_for_series(series_df: pd.DataFrame, interval_minutes: int = 15) -> pd.DataFrame:
    """
    Takes ONE KPI's time series for ONE node (already sorted by time)
    and adds a bunch of new "clue" columns that a model can learn from.

    series_df: must have columns "timestamp" and "value", sorted oldest
        to newest, for a SINGLE (node, kpi) combination.

    Returns the same table with new feature columns added.
    """
    df = series_df.sort_values("timestamp").reset_index(drop=True).copy()

    # How many rows make up 1 hour and 1 day, based on our measurement
    # interval (e.g. if we measure every 15 minutes, 1 hour = 4 rows).
    points_per_hour = max(int(60 / interval_minutes), 1)
    points_per_day = points_per_hour * 24

    # ---- LAG FEATURES: "what was the value N steps ago?" ----
    # .shift(N) simply looks N ROWS back in time for each row.
    df["lag_15min"] = df["value"].shift(1)
    df["lag_1hour"] = df["value"].shift(points_per_hour)
    df["lag_1day"] = df["value"].shift(points_per_day)

    # ---- ROLLING FEATURES: "what has the recent trend looked like?" ----
    # rolling(window).mean()/.std() summarize the last N readings into
    # one "recent average" and "recent wobble amount" number.
    # We shift(1) first so today's own value never leaks into its own
    # "recent history" summary (that would be cheating / data leakage).
    df["rolling_mean_1hour"] = df["value"].shift(1).rolling(points_per_hour, min_periods=2).mean()
    df["rolling_std_1hour"] = df["value"].shift(1).rolling(points_per_hour, min_periods=2).std()
    df["rolling_mean_1day"] = df["value"].shift(1).rolling(points_per_day, min_periods=8).mean()

    # ---- TREND FEATURE: "is it currently going up or down?" ----
    # Simple trick: current recent average MINUS an older recent
    # average = positive means "going up," negative means "going down."
    df["trend_1hour"] = df["rolling_mean_1hour"] - df["lag_1hour"]

    # ---- TIME FEATURES: "what time of day / day of week is it?" ----
    # We use SIN/COS ("cyclical encoding") instead of just the raw hour
    # number (0-23). Why? Because hour 23 and hour 0 are actually right
    # NEXT to each other in real life (11pm is close to midnight!), but
    # as plain numbers, 23 and 0 look FAR apart to a model. Sin/cos
    # wraps the numbers around a circle so the model correctly
    # understands "23:00 is basically the same time as 00:00."
    hour_of_day = df["timestamp"].dt.hour + df["timestamp"].dt.minute / 60.0
    df["hour_sin"] = np.sin(2 * np.pi * hour_of_day / 24)
    df["hour_cos"] = np.cos(2 * np.pi * hour_of_day / 24)

    day_of_week = df["timestamp"].dt.dayofweek  # Monday=0 ... Sunday=6
    df["day_sin"] = np.sin(2 * np.pi * day_of_week / 7)
    df["day_cos"] = np.cos(2 * np.pi * day_of_week / 7)

    return df


# The list of feature column names our models will actually be trained
# on - kept in ONE place so the training code and prediction code
# always agree on exactly which columns to use.
FEATURE_COLUMNS = [
    "lag_15min", "lag_1hour", "lag_1day",
    "rolling_mean_1hour", "rolling_std_1hour", "rolling_mean_1day",
    "trend_1hour",
    "hour_sin", "hour_cos", "day_sin", "day_cos",
]
