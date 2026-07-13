# Core KPIs Project1 — AI-Based LTE Core (EPC) KPI Management Platform

An AI-powered system that watches the **Top 15 LTE Core (EPC) KPIs**,
detects anomalies, scores overall network health, and predicts KPI
degradation hours before it happens — built to be plugged into a real
mobile operator's network.

Every line of code in this project has a plain-English comment above
it, written so a 6th-grade student could follow along.

## Project Status: All 5 Phases Complete ✅

- [x] **Phase 1** — Project skeleton, config system, swappable data layer (CSV ↔ MySQL), KPI data simulator
- [x] **Phase 2** — Anomaly detection engine (threshold + statistical + ML, combined)
- [x] **Phase 3** — Health scoring system (0–100 score, per-node + network-wide, with trend)
- [x] **Phase 4** — Prediction engine (forecasts KPI values 1h/4h/24h ahead, flags predicted degradation)
- [x] **Phase 5** — Interactive dashboard (Streamlit) + alerting system

## Running the Dashboard (Phase 5)

```bash
pip install -r requirements.txt
streamlit run src/dashboard/app.py
```

This opens a browser tab with: overall network health, per-node health
cards, a live anomaly table, predicted-degradation alerts, and an
interactive KPI trend chart with warning/critical reference lines.

**Note:** the dashboard was written carefully following correct
Streamlit conventions, but — unlike every other part of this project —
it could not be test-run in the sandbox this was built in (no internet
access to install Streamlit there). All the underlying data logic it
depends on WAS fully tested separately. Please let me know what you
see when you run it, especially if anything looks off.

## Running Everything Without a Dashboard

```bash
python run_full_pipeline.py
```
Runs all 5 phases end-to-end from the command line: loads data, detects
anomalies, scores health, predicts degradation, and sends alerts
(console + `data/alerts.log`). Good for a quick sanity check or as a
starting point for a scheduled job (e.g. cron) on a real server.

## Alerting (Phase 5)

`src/dashboard/alerting.py`'s `AlertManager` logs every warning/critical
anomaly and predicted-degradation alert to `data/alerts.log`, and
prints them to the console. It's built to make adding REAL
notifications (email, SMS, Slack) later a one-function job — see the
`add_notifier()` docstring for a ready-to-fill-in email example. No
other code in the project needs to change when you wire up real
notifications.

**Production note:** `run_full_pipeline.py` currently re-analyzes the
full historical dataset every run (fine for testing, but would
duplicate-alert on old problems in production) — in a real deployment,
feed only new data since the last run into `process_anomaly_results()`.

## How Prediction Works (Phase 4)

1. **`feature_engineering.py`** — turns raw KPI history into "clues" a
   model can learn from: recent values (15 min / 1 hour / 1 day ago),
   rolling averages and trend, plus time-of-day and day-of-week
   (using sin/cos "cyclical encoding" so 11pm and midnight are
   correctly understood as close together).
2. **`forecaster.py`** — trains a separate RandomForest model per
   (node, KPI, horizon) combination — one model each for "1 hour
   ahead," "4 hours ahead," and "24 hours ahead" — and predicts the
   KPI's likely future value from the most recent data.
3. **`degradation_predictor.py`** — runs every predicted value through
   the SAME threshold rules from Phase 2, so a "predicted critical"
   means exactly the same thing as a "current critical," and produces
   ready-to-display alert messages like *"[CRITICAL] In ~4h, Attach
   Success Rate on node_1 is predicted to reach 91.1%"*.

**Note on training time:** training all models (3 nodes × 15 KPIs × 3
horizons = 135 models) took about 3 minutes on this sandbox's single
CPU core; a real server with more cores will be significantly faster
(the code already uses all available cores via `n_jobs=-1`). In
production, you'd train periodically (e.g. nightly) and reuse the
trained `KPIForecaster` for fast predictions throughout the day.

## How Health Scoring Works (Phase 3)

1. **`kpi_normalizer.py`** — converts each KPI's raw value (whatever
   its unit) into a common 0–100 "goodness score": 100 = perfectly
   healthy, 70 = right at the warning line, 40 = right at the critical
   line, trending to 0 the further past critical it gets.
2. **`health_calculator.py`** — combines all 15 per-KPI scores into
   one overall score per node, using each KPI's `weight` from the
   config (so Core Node Availability matters more than Throughput). If
   Phase 2's anomaly engine flagged a KPI as warning/critical at that
   moment, an extra penalty is applied. Also rolls per-node scores up
   into one network-wide score, always calling out the **worst** node
   specifically (a good average can hide one sick node).
3. **`health_trend.py`** — calculates health score across a stretch of
   time and compares the recent average against the period just
   before it, to label the trend as improving / worsening / stable —
   an early warning signal, not just a single snapshot number.

Every score comes with a full **breakdown** (`kpi_breakdown` in the
result) showing exactly how each of the 15 KPIs contributed — no
"black box" numbers, everything is traceable back to real values.

## How Anomaly Detection Works (Phase 2)

Three detectors run on every KPI reading, and the engine reports the
**worst (most serious)** of their three opinions — a safety-first
"don't miss a real problem" approach:

1. **Threshold detector** (`threshold_detector.py`) — checks each
   reading against the warning/critical lines defined in
   `kpi_config.yaml`. Simple, instant, fully explainable.
2. **Statistical detector** (`statistical_detector.py`) — uses a
   rolling Z-score to catch a KPI behaving unusually **compared to its
   own recent normal**, even while still technically inside the safe
   zone. Often an early warning before a hard threshold is crossed.
3. **ML detector** (`ml_detector.py`) — uses scikit-learn's Isolation
   Forest to catch unusual **combinations** across all 15 KPIs at once
   (each one slightly "off," but the combination is a real problem).

`anomaly_engine.py` ties all three together (`AnomalyDetectionEngine`)
and produces one final severity + a plain-English reason per reading,
plus a `summarize_anomalies()` helper for a quick "what needs my
attention" view.

## The 15 KPIs Being Tracked

See `config/kpi_config.yaml` for the full rulebook (normal ranges,
warning/critical thresholds, and importance weight for each KPI):
Attach Success Rate, E-RAB Setup Success Rate, E-RAB Drop Rate, Paging
Success Rate, SGW/PGW Session Setup Success Rate, HSS Authentication
Success Rate, GTP-C Signaling Success Rate, GTP-U Packet Loss Rate,
Handover Success Rate, VoLTE/IMS Registration Success Rate, Core
Network Latency, Average Throughput, PDN Connectivity Success Rate,
Core Node Availability.

## Project Structure

```
core-kpis-project1/
├── config/
│   └── kpi_config.yaml       # all 15 KPI rules + data source settings (edit this, not the code!)
├── data/
│   ├── kpi_data.csv           # generated fake data (git-ignored, regenerate anytime)
│   └── kpi_data_sample.csv    # small sample kept in git so you can see the shape of the data
├── src/
│   ├── data_layer/            # swappable data access: CSV today, MySQL when you're ready
│   │   ├── base_data_source.py     # the "rulebook" (interface) all data sources follow
│   │   ├── csv_data_source.py      # CSV implementation (active by default)
│   │   ├── mysql_data_source.py    # MySQL implementation (ready to switch on)
│   │   └── data_source_factory.py  # reads config and hands back the right data source
│   ├── simulator/
│   │   └── kpi_simulator.py    # generates realistic practice data with injected anomalies
│   ├── anomaly_detection/     # (Phase 2)
│   ├── health_scoring/        # (Phase 3)
│   ├── prediction/            # (Phase 4)
│   └── dashboard/             # (Phase 5)
├── tests/
│   └── test_data_layer.py     # automated checks for the data layer
├── requirements.txt
└── README.md
```

## How the CSV → MySQL Switch Works

The whole project talks to data through one shared "rulebook"
(`BaseKPIDataSource`) with 3 functions: `fetch_kpi_data`,
`fetch_latest_kpi_snapshot`, `save_kpi_data`. Both `CSVKPIDataSource`
and `MySQLKPIDataSource` follow this same rulebook, so nothing outside
`src/data_layer/` needs to change when you switch.

**To switch from CSV to a real MySQL server:**
1. `pip install sqlalchemy pymysql`
2. Create the `kpi_measurements` table in MySQL (SQL statement is in
   the docstring at the top of `src/data_layer/mysql_data_source.py`)
3. In `config/kpi_config.yaml`, fill in your MySQL host/database/user
   under `data_source.mysql`, and set `data_source.type: "mysql"`
4. (Recommended) set your password via an environment variable instead
   of the config file: `export DB_PASSWORD=yourpassword`
5. That's it — every other part of the system keeps working unchanged.

## Getting Started

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate 30 days of realistic practice KPI data (CSV by default)
python -m src.simulator.kpi_simulator

# 3. Run the automated tests
python -m pytest tests/
```

## Version Control

This project uses Git. Each completed phase is committed separately
so we always have a clean, working checkpoint to roll back to if
needed. See `git log` for history.
