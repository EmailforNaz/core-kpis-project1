"""
kpi_simulator.py

WHAT IS THIS FILE FOR? (explained simply)
------------------------------------------
Right now, we don't have a real 4G network sending us real numbers.
So this file PRETENDS to be one. It creates fake, but REALISTIC,
KPI numbers for the past 30 days, one reading every 15 minutes, for
15 KPIs, across a few pretend network nodes (core sites).

Why "realistic" matters:
- Real KPIs are not random noise. They have a DAILY PATTERN (busier
  during the day, quieter at night - like how more people use their
  phones at lunchtime than at 3 AM).
- Real KPIs occasionally have BAD MOMENTS (an outage, congestion, a
  software bug) where the numbers suddenly get much worse for a while
  before recovering. We call these "anomalies" or "degradation events."

We need FAKE bad moments on purpose, so that later, our anomaly
detector and predictor have something real to practice catching!
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

# We import our settings-loader so we can read kpi_config.yaml.
from src.data_layer.data_source_factory import load_config


def _generate_daily_pattern(num_points_per_day: int) -> np.ndarray:
    """
    Creates a smooth wave that goes up during "daytime" hours and down
    during "nighttime" hours, repeating every day - like a heartbeat
    for network traffic. We use a sine wave (a math curve that goes up
    and down smoothly) because real traffic patterns look similar to it.

    Returns a list of numbers between 0 and 1, one for every measurement
    slot in a single day (e.g. 96 slots if we measure every 15 minutes).
    """
    # np.linspace makes evenly spaced numbers - here, from 0 to 2*pi,
    # which is exactly "one full wave cycle" in math.
    x = np.linspace(0, 2 * np.pi, num_points_per_day, endpoint=False)

    # We shift the wave so it peaks around midday and dips at night,
    # then squeeze it into a 0-to-1 range (0 = quietest, 1 = busiest).
    wave = (np.sin(x - np.pi / 2) + 1) / 2
    return wave


def _simulate_single_kpi(
    kpi_name: str,
    kpi_settings: dict,
    timestamps: pd.DatetimeIndex,
    anomaly_probability: float,
    random_generator: np.random.Generator,
) -> np.ndarray:
    """
    Creates one full time-series (list of values over time) for ONE
    KPI, for ONE node. This includes:
      1. A normal, healthy baseline value
      2. A gentle daily up-and-down wave (busier in the day)
      3. Small random "noise" (nothing is ever perfectly smooth in
         real life)
      4. Occasional injected "anomaly events" - short periods where
         the KPI suddenly gets much worse, then slowly recovers
         (like a real network problem being fixed)
    """
    num_points = len(timestamps)

    # Step 1: figure out the healthy baseline (middle of the normal range).
    normal_min = kpi_settings["normal_min"]
    normal_max = kpi_settings["normal_max"]
    baseline = (normal_min + normal_max) / 2

    # How "wide" the normal range is - used to scale randomness/waves
    # sensibly (a KPI that ranges 0-1 shouldn't wobble by +/-50).
    normal_range_width = normal_max - normal_min

    # Step 2: build a repeating daily wave (24 hours worth of pattern,
    # repeated for as many days as we are simulating).
    points_per_day = int(24 * 60 / (kpi_settings.get("_interval_minutes", 15)))
    daily_wave_one_day = _generate_daily_pattern(points_per_day)
    # np.tile repeats the one-day pattern enough times to cover ALL our
    # timestamps, then we trim it to the exact right length.
    repeats_needed = int(np.ceil(num_points / points_per_day))
    daily_wave = np.tile(daily_wave_one_day, repeats_needed)[:num_points]

    # For KPIs where "higher is better" (like success rates), traffic
    # being busier can push the KPI slightly DOWN (more load = more
    # chance of failures). For "lower is better" KPIs (like latency),
    # busier traffic pushes the number slightly UP (more load = slower).
    # We use a small wave effect (10% of the normal range) to keep it
    # realistic without breaking the normal range on a good day.
    wave_strength = 0.1 * normal_range_width
    if kpi_settings["direction"] == "higher_is_better":
        wave_effect = -wave_strength * daily_wave
    else:
        wave_effect = wave_strength * daily_wave

    # Step 3: add small random noise (natural, everyday fluctuation).
    noise_strength = 0.05 * normal_range_width
    noise = random_generator.normal(loc=0, scale=noise_strength, size=num_points)

    # Put together the "normal day" signal: baseline + daily wave + noise.
    values = baseline + wave_effect + noise

    # Step 4: sprinkle in some anomaly events (bad moments).
    # We decide, for each time slot, if a NEW anomaly should START there.
    anomaly_starts = random_generator.random(num_points) < anomaly_probability

    for start_index in np.where(anomaly_starts)[0]:
        # Each anomaly lasts somewhere between 2 and 12 measurement
        # points (30 minutes to 3 hours, at 15-minute intervals).
        duration = random_generator.integers(2, 13)
        end_index = min(start_index + duration, num_points)

        # How severe is this particular bad moment? We pick a random
        # severity between "noticeable" and "quite severe."
        severity = random_generator.uniform(0.3, 1.0) * normal_range_width

        # The KPI gets WORSE during the anomaly (down for
        # higher-is-better KPIs, up for lower-is-better KPIs), then
        # eases back to normal - we simulate that "easing back" with a
        # shape that is strongest at the start and fades out, like a
        # real recovery curve.
        recovery_shape = np.linspace(1, 0, end_index - start_index)
        if kpi_settings["direction"] == "higher_is_better":
            values[start_index:end_index] -= severity * recovery_shape
        else:
            values[start_index:end_index] += severity * recovery_shape

    # Step 5: keep percentage KPIs sensible (never below 0% or above
    # 100%), since a "101% success rate" would not make real-world sense.
    if kpi_settings["unit"] == "%":
        values = np.clip(values, 0, 100)
    else:
        # For non-percentage KPIs (like latency or throughput), we just
        # make sure we never go below zero (can't have negative speed!).
        values = np.clip(values, 0, None)

    return values


def generate_simulated_dataset(config: dict = None) -> pd.DataFrame:
    """
    The MAIN function of this file. Builds a complete, realistic, fake
    KPI dataset for ALL 15 KPIs, across all simulated nodes, across the
    whole simulated time period, and returns it as one big pandas table.
    """
    if config is None:
        config = load_config()

    sim_settings = config["simulation"]
    kpi_definitions = config["kpis"]

    # A "random generator with a fixed seed" means: every time we run
    # this, we get the SAME "random" fake data. This is helpful for
    # testing, so results don't change unexpectedly between runs.
    random_generator = np.random.default_rng(seed=42)

    # Build the full list of timestamps: one every N minutes, starting
    # at start_date, for the requested number of days.
    start_date = pd.to_datetime(sim_settings["start_date"])
    interval_minutes = sim_settings["interval_minutes"]
    total_points = int(sim_settings["days"] * 24 * 60 / interval_minutes)
    timestamps = pd.date_range(
        start=start_date, periods=total_points, freq=f"{interval_minutes}min"
    )

    all_rows = []  # we will collect every (timestamp, node, kpi, value) row here

    # Loop through every pretend network node/site.
    for node_number in range(1, sim_settings["num_nodes"] + 1):
        node_id = f"node_{node_number}"

        # Loop through every one of our 15 KPIs.
        for kpi_name, kpi_settings in kpi_definitions.items():
            # Stuff the interval size into the settings dict temporarily,
            # so _simulate_single_kpi knows how many points make one day.
            kpi_settings_with_interval = dict(kpi_settings)
            kpi_settings_with_interval["_interval_minutes"] = interval_minutes

            values = _simulate_single_kpi(
                kpi_name=kpi_name,
                kpi_settings=kpi_settings_with_interval,
                timestamps=timestamps,
                anomaly_probability=sim_settings["anomaly_probability"],
                random_generator=random_generator,
            )

            # Turn this KPI's values into proper table rows.
            node_kpi_df = pd.DataFrame({
                "timestamp": timestamps,
                "node_id": node_id,
                "kpi_name": kpi_name,
                "value": np.round(values, 3),  # round to 3 decimals, tidy numbers
            })
            all_rows.append(node_kpi_df)

    # Stack all the small tables into one big table.
    full_dataset = pd.concat(all_rows, ignore_index=True)
    return full_dataset.sort_values(["timestamp", "node_id", "kpi_name"]).reset_index(drop=True)


# This special block only runs if we execute THIS file directly
# (e.g. "python src/simulator/kpi_simulator.py"), not if some other
# file just imports functions from it. It's a common Python pattern
# used to make a file "runnable" on its own for quick testing.
if __name__ == "__main__":
    from src.data_layer.data_source_factory import get_data_source

    print("Loading settings from kpi_config.yaml...")
    config = load_config()

    print("Generating realistic fake KPI data for 30 days... (this may take a few seconds)")
    dataset = generate_simulated_dataset(config)
    print(f"Generated {len(dataset):,} total measurement rows.")

    print("Saving the fake data using our configured data source (CSV by default)...")
    data_source = get_data_source(config)
    data_source.save_kpi_data(dataset)
    print(f"Done! Data saved to: {config['data_source']['csv']['file_path']}")
