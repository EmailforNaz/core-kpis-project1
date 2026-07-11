# Core KPIs Project1 — AI-Based LTE Core (EPC) KPI Management Platform

An AI-powered system that watches the **Top 15 LTE Core (EPC) KPIs**,
detects anomalies, scores overall network health, and predicts KPI
degradation hours before it happens — built to be plugged into a real
mobile operator's network.

Every line of code in this project has a plain-English comment above
it, written so a 6th-grade student could follow along.

## Project Status: Phase 2 Complete ✅

- [x] **Phase 1** — Project skeleton, config system, swappable data layer (CSV ↔ MySQL), KPI data simulator
- [x] **Phase 2** — Anomaly detection engine (threshold + statistical + ML, combined)
- [ ] Phase 3 — Health scoring system
- [ ] Phase 4 — Prediction engine (forecast degradation hours ahead)
- [ ] Phase 5 — Dashboard + alerting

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
