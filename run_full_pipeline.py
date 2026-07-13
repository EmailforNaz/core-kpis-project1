"""
run_full_pipeline.py

WHAT IS THIS FILE FOR? (explained simply)
------------------------------------------
This is a simple, no-dashboard-needed way to run EVERYTHING we've
built (Phases 1-5) from the command line in one go: load data, detect
anomalies, calculate health, predict degradation, and send alerts.

This is useful for:
  - A quick end-to-end check that everything still works together
  - Running as a scheduled job (e.g. a cron job every 15 minutes on a
    real server) that just does the monitoring work and raises alerts,
    without needing anyone to have a dashboard open
  - A simple starting point if you want to wire this into your OWN
    existing NOC tools instead of using the Streamlit dashboard

HOW TO RUN THIS:
    python run_full_pipeline.py
"""

from src.data_layer.data_source_factory import get_data_source, load_config
from src.anomaly_detection.anomaly_engine import AnomalyDetectionEngine, summarize_anomalies
from src.health_scoring.health_calculator import calculate_health_score, calculate_network_wide_score
from src.prediction.forecaster import KPIForecaster
from src.prediction.degradation_predictor import predict_degradation, summarize_predicted_alerts
from src.dashboard.alerting import AlertManager


def main():
    print("=" * 70)
    print("Core KPIs Project1 — Full Pipeline Run")
    print("=" * 70)

    # ---- Step 1: Load configuration and data ----
    print("\n[1/5] Loading configuration and KPI data...")
    config = load_config()
    data_source = get_data_source(config)
    data = data_source.fetch_kpi_data()
    print(f"      Loaded {len(data):,} rows across {data['node_id'].nunique()} nodes and {data['kpi_name'].nunique()} KPIs.")

    if data.empty:
        print("      No data found! Run: python -m src.simulator.kpi_simulator")
        return

    # ---- Step 2: Anomaly detection ----
    print("\n[2/5] Running anomaly detection (threshold + statistical + ML)...")
    engine = AnomalyDetectionEngine(kpi_definitions=config["kpis"])
    analyzed_data = engine.analyze(data)
    anomaly_summary = summarize_anomalies(analyzed_data)
    print(f"      Found {len(anomaly_summary)} KPI/node combinations with active warnings or critical issues.")

    # ---- Step 3: Health scoring ----
    print("\n[3/5] Calculating health scores...")
    latest = data.sort_values("timestamp").groupby(["node_id", "kpi_name"]).tail(1)
    latest_anomalies = analyzed_data.sort_values("timestamp").groupby(["node_id", "kpi_name"]).tail(1)
    anomaly_severities = {
        (row["node_id"], row["kpi_name"]): row["final_severity"]
        for _, row in latest_anomalies.iterrows()
    }
    node_scores = calculate_health_score(latest, config["kpis"], anomaly_severities=anomaly_severities)
    network_score = calculate_network_wide_score(node_scores)
    print(f"      Overall Network Health: {network_score['network_health_score']} / 100 ({network_score['network_health_grade']})")
    for _, row in node_scores.iterrows():
        print(f"        - {row['node_id']}: {row['health_score']} / 100 ({row['health_grade']})")

    # ---- Step 4: Prediction ----
    print("\n[4/5] Training prediction models and forecasting degradation (this takes a while)...")
    forecaster = KPIForecaster(interval_minutes=config["simulation"]["interval_minutes"])
    forecaster.train(data)
    prediction_results = predict_degradation(data, config["kpis"], forecaster=forecaster)
    predicted_alerts = summarize_predicted_alerts(prediction_results)
    print(f"      {len(predicted_alerts)} predicted degradation alert(s) found.")

    # ---- Step 5: Send alerts ----
    print("\n[5/5] Sending alerts (console + log file at data/alerts.log)...")
    # IMPORTANT PRODUCTION NOTE: this demo script re-analyzes and
    # re-alerts on the ENTIRE historical dataset every time it runs,
    # which is fine for testing but would flood a real NOC with
    # duplicate alerts for old, already-known problems. In a real
    # deployment, you would only feed NEW data since the last run into
    # process_anomaly_results() (e.g. "only readings from the last 15
    # minutes"), so each alert only fires once, when it first happens.
    alert_manager = AlertManager()
    alert_manager.process_anomaly_results(analyzed_data)
    alert_manager.process_predicted_alerts(predicted_alerts)

    print("\n" + "=" * 70)
    print("Pipeline run complete.")
    print("=" * 70)


if __name__ == "__main__":
    main()
