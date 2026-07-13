"""
forecaster.py

WHAT IS THIS FILE FOR? (explained simply)
------------------------------------------
This is where the actual "predict the future" magic happens. For each
KPI on each node, we train a small machine learning model whose ONLY
job is: "given the clues (recent values, trend, time of day), guess
what this KPI's value will be a few hours from now."

We train SEPARATE models for each "how far ahead" question, because
predicting 1 hour ahead is a different, easier job than predicting 24
hours ahead - this is called "direct multi-horizon forecasting," and
it's simpler and more reliable than trying to make one model do
everything.

We use RandomForestRegressor from scikit-learn - think of it as
hundreds of simple decision trees ("if the last hour trended down AND
it's evening, predict a lower value...") all voting together and
averaging their guesses, which tends to give more reliable answers
than any single simple guess.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from src.prediction.feature_engineering import build_features_for_series, FEATURE_COLUMNS


# The forecast horizons we support, named in a friendly way, and how
# many 15-minute measurement steps ahead each one represents.
# (e.g. "4_hours" = 16 steps ahead, since 16 * 15 minutes = 4 hours)
def _horizon_steps(hours: float, interval_minutes: int) -> int:
    return max(int(round(hours * 60 / interval_minutes)), 1)


DEFAULT_HORIZONS_HOURS = [1, 4, 24]


class KPIForecaster:
    """
    Holds one trained prediction model PER (node, kpi, horizon)
    combination. We wrap this in a class so we can train everything
    once and reuse the trained models many times, instead of retraining
    from scratch every time we want a new prediction (which would be
    slow and wasteful, just like we did for the ML anomaly detector).
    """

    def __init__(self, interval_minutes: int = 15, horizons_hours=None):
        self.interval_minutes = interval_minutes
        self.horizons_hours = horizons_hours or DEFAULT_HORIZONS_HOURS

        # This dictionary will hold every trained model, keyed by
        # (node_id, kpi_name, horizon_hours) -> trained model object.
        self.models = {}

        # We also remember the LATEST feature row for each (node, kpi),
        # so that when we want a live prediction, we don't have to
        # re-process the whole history again - we just reuse it.
        self.latest_features = {}

    def train(self, historical_data: pd.DataFrame, min_rows_required: int = 200):
        """
        Trains one model per (node, kpi, horizon) combination using the
        given historical data.

        min_rows_required: we skip training a model if there simply
            isn't enough history yet to learn a reliable pattern from -
            better to honestly skip than to train a model on too little
            data and give false confidence.
        """
        # Process each (node, kpi) time series separately, since each
        # one needs its own dedicated model(s).
        for (node_id, kpi_name), group in historical_data.groupby(["node_id", "kpi_name"]):
            featured = build_features_for_series(group, self.interval_minutes)

            if len(featured) < min_rows_required:
                # Not enough history for this KPI/node yet - skip it
                # rather than training an unreliable model.
                continue

            # Remember the most recent feature row - this is what we'll
            # feed into the model later to predict the FUTURE from
            # "right now."
            self.latest_features[(node_id, kpi_name)] = featured.iloc[[-1]][FEATURE_COLUMNS]

            for horizon_hours in self.horizons_hours:
                steps_ahead = _horizon_steps(horizon_hours, self.interval_minutes)

                # Build the TARGET column: "the value N steps in the
                # FUTURE from this row." shift(-N) looks FORWARD in
                # time (negative shift = look ahead, instead of behind).
                target = featured["value"].shift(-steps_ahead)

                # Only keep rows where we have BOTH complete features
                # AND a known future target to learn from.
                training_rows = featured[FEATURE_COLUMNS].copy()
                training_rows["target"] = target
                training_rows = training_rows.dropna()

                if len(training_rows) < min_rows_required:
                    continue

                X = training_rows[FEATURE_COLUMNS]
                y = training_rows["target"]

                # n_estimators=100 trees, each trained on a random
                # slice of the data - a solid, reliable default for
                # this kind of tabular forecasting problem. (You can
                # raise this for slightly better accuracy at the cost
                # of slower training, or lower it for faster training.)
                model = RandomForestRegressor(
                    n_estimators=100,
                    max_depth=8,          # keeps trees simple, avoids overfitting to noise
                    min_samples_leaf=5,    # avoids trees memorizing single weird points
                    random_state=42,
                    n_jobs=-1,              # use all available CPU cores to train faster
                )
                model.fit(X, y)

                self.models[(node_id, kpi_name, horizon_hours)] = model

    def predict_latest(self, node_id: str, kpi_name: str, horizon_hours: float):
        """
        Predicts what this KPI's value will likely be `horizon_hours`
        from NOW (using the most recent data we trained on).

        Returns the predicted value (a plain number), or None if we
        don't have a trained model for this combination (e.g. too
        little history was available at training time).
        """
        key = (node_id, kpi_name, horizon_hours)
        if key not in self.models:
            return None

        feature_row = self.latest_features.get((node_id, kpi_name))
        if feature_row is None:
            return None

        model = self.models[key]
        prediction = model.predict(feature_row)[0]
        return float(prediction)

    def predict_all(self) -> pd.DataFrame:
        """
        Convenience function: predicts EVERY (node, kpi, horizon)
        combination we have a trained model for, all at once, and
        returns it as one tidy table. Handy for building a full
        "predicted degradation" report in one go.
        """
        rows = []
        for (node_id, kpi_name, horizon_hours), model in self.models.items():
            predicted_value = self.predict_latest(node_id, kpi_name, horizon_hours)
            if predicted_value is not None:
                rows.append({
                    "node_id": node_id,
                    "kpi_name": kpi_name,
                    "horizon_hours": horizon_hours,
                    "predicted_value": round(predicted_value, 3),
                })
        return pd.DataFrame(rows)
