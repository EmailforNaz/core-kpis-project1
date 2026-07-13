"""
app.py

WHAT IS THIS FILE FOR? (explained simply)
------------------------------------------
This is the actual DASHBOARD - the web page a NOC engineer would open
every morning (or keep open all day) to see "how is our 4G core doing
right now?" It brings together EVERYTHING we built in Phases 1-4 into
one visual page:
  - One big number: overall network health (0-100)
  - A card for each core node, showing its own health
  - A table of current anomalies (Phase 2)
  - A table of predicted future problems (Phase 4)
  - Charts showing how KPIs have been behaving over time

HOW TO RUN THIS (do this on YOUR computer, not in a plain Python shell):
    pip install -r requirements.txt
    streamlit run src/dashboard/app.py

This will open a web browser tab automatically with the live dashboard.
"""

import sys
import os

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from src.data_layer.data_source_factory import get_data_source, load_config
from src.anomaly_detection.anomaly_engine import AnomalyDetectionEngine, summarize_anomalies
from src.health_scoring.health_calculator import calculate_health_score, calculate_network_wide_score
from src.prediction.forecaster import KPIForecaster
from src.prediction.degradation_predictor import predict_degradation, summarize_predicted_alerts


# st.set_page_config MUST be the very first Streamlit command in the
# whole app - it sets up the browser tab title and page layout.
st.set_page_config(
    page_title="LTE Core (EPC) KPI Health Dashboard",
    page_icon="📡",
    layout="wide",  # use the full width of the browser window, not a narrow column
)


# ============================================================================
# CACHED DATA LOADING
# WHAT IS @st.cache_data? Streamlit normally re-runs your ENTIRE script
# from top to bottom every single time you click ANYTHING on the page
# (like changing a dropdown). Without caching, that would mean
# re-loading all 130,000+ rows of data and re-training every ML model
# EVERY time you click something - painfully slow! @st.cache_data tells
# Streamlit: "remember the result of this function, and only re-run it
# if the input arguments actually changed" - like a chef prepping
# ingredients once in the morning instead of re-chopping onions every
# single time an order comes in.
# ============================================================================

@st.cache_data
def load_config_and_data():
    """Loads our settings file and all historical KPI data (cached so it only runs once)."""
    config = load_config()
    data_source = get_data_source(config)
    data = data_source.fetch_kpi_data()
    return config, data


@st.cache_data
def run_anomaly_detection(_config: dict, data: pd.DataFrame):
    """
    Runs the Phase 2 anomaly engine on the data (cached - this can be
    slow-ish since it trains an ML model, so we don't want to redo it
    on every click).
    NOTE: the underscore in `_config` tells Streamlit "don't try to
    check if this argument changed" (dictionaries aren't easily
    comparable) - we rely on `data` changing to know when to re-run.
    """
    engine = AnomalyDetectionEngine(kpi_definitions=_config["kpis"])
    return engine.analyze(data)


@st.cache_data
def run_health_scoring(_config: dict, data: pd.DataFrame, _analyzed_data: pd.DataFrame):
    """Calculates the current health score for every node, using the latest reading of each KPI."""
    latest = data.sort_values("timestamp").groupby(["node_id", "kpi_name"]).tail(1)

    # Build a quick lookup of the CURRENT anomaly severity for each
    # (node, kpi), using only the anomaly result at the very latest
    # timestamp for each KPI (we don't want old anomalies penalizing
    # today's health score).
    latest_timestamp_per_kpi = _analyzed_data.sort_values("timestamp").groupby(
        ["node_id", "kpi_name"]
    ).tail(1)
    anomaly_severities = {
        (row["node_id"], row["kpi_name"]): row["final_severity"]
        for _, row in latest_timestamp_per_kpi.iterrows()
    }

    node_scores = calculate_health_score(latest, _config["kpis"], anomaly_severities=anomaly_severities)
    network_score = calculate_network_wide_score(node_scores)
    return node_scores, network_score


@st.cache_data
def run_predictions(_config: dict, data: pd.DataFrame):
    """
    Trains the Phase 4 forecaster and predicts future degradation.
    This is the SLOWEST step (training ~135 ML models), so caching
    here matters most of all - we do NOT want this re-running every
    time someone clicks a button on the page.
    """
    forecaster = KPIForecaster(interval_minutes=_config["simulation"]["interval_minutes"])
    forecaster.train(data)
    results = predict_degradation(data, _config["kpis"], forecaster=forecaster)
    alerts = summarize_predicted_alerts(results)
    return alerts


# ============================================================================
# PAGE HEADER
# ============================================================================
st.title("📡 LTE Core (EPC) KPI Health Dashboard")
st.caption("AI-powered monitoring for the Top 15 EPC KPIs — anomaly detection, health scoring, and degradation prediction")

with st.spinner("Loading KPI data..."):
    config, data = load_config_and_data()

if data.empty:
    st.error("No KPI data found. Run `python -m src.simulator.kpi_simulator` first to generate practice data.")
    st.stop()

with st.spinner("Running anomaly detection (this trains a small ML model, may take a moment)..."):
    analyzed_data = run_anomaly_detection(config, data)

with st.spinner("Calculating health scores..."):
    node_scores, network_score = run_health_scoring(config, data, analyzed_data)


# ============================================================================
# TOP ROW: OVERALL NETWORK HEALTH
# ============================================================================
st.divider()
top_col1, top_col2, top_col3 = st.columns([1, 1, 2])

with top_col1:
    st.metric(
        "Overall Network Health",
        f"{network_score['network_health_score']} / 100",
        network_score["network_health_grade"],
    )

with top_col2:
    worst = network_score["worst_node"]
    if worst is not None:
        st.metric(
            f"Weakest Node ({worst['node_id']})",
            f"{worst['health_score']} / 100",
            worst["health_grade"],
        )

with top_col3:
    st.write("**Data covers:**")
    st.write(f"{data['timestamp'].min()} → {data['timestamp'].max()} ({data['node_id'].nunique()} nodes, {data['kpi_name'].nunique()} KPIs)")


# ============================================================================
# PER-NODE HEALTH CARDS
# ============================================================================
st.divider()
st.subheader("Health by Node")

node_columns = st.columns(len(node_scores))
for col, (_, node_row) in zip(node_columns, node_scores.iterrows()):
    with col:
        grade_color = {
            "Excellent": "🟢", "Good": "🟢", "Degraded": "🟠", "Critical": "🔴",
        }.get(node_row["health_grade"], "⚪")
        st.markdown(f"### {grade_color} {node_row['node_id']}")
        st.metric("Health Score", f"{node_row['health_score']} / 100", node_row["health_grade"])


# ============================================================================
# CURRENT ANOMALIES TABLE (Phase 2)
# ============================================================================
st.divider()
st.subheader("🚨 Current Anomalies")

anomaly_summary = summarize_anomalies(analyzed_data)
if anomaly_summary.empty:
    st.success("No active anomalies detected — all KPIs are behaving normally.")
else:
    st.dataframe(
        anomaly_summary,
        use_container_width=True,
        column_config={
            "node_id": "Node",
            "kpi_name": "KPI",
            "warning_count": "Warning Count",
            "critical_count": "Critical Count",
            "worst_severity": "Worst Severity",
            "worst_reason": "Worst Reason",
            "worst_timestamp": "When",
        },
    )


# ============================================================================
# PREDICTED DEGRADATION (Phase 4)
# ============================================================================
st.divider()
st.subheader("🔮 Predicted Degradation (Next 1h / 4h / 24h)")

with st.spinner("Training prediction models — this can take a couple of minutes the first time..."):
    predicted_alerts = run_predictions(config, data)

if predicted_alerts.empty:
    st.success("No degradation predicted in the next 24 hours — the network looks set to stay healthy.")
else:
    st.dataframe(
        predicted_alerts[["node_id", "kpi_name", "horizon_hours", "predicted_value", "predicted_severity", "alert_message"]],
        use_container_width=True,
        column_config={
            "node_id": "Node",
            "kpi_name": "KPI",
            "horizon_hours": "Hours Ahead",
            "predicted_value": "Predicted Value",
            "predicted_severity": "Severity",
            "alert_message": "Alert",
        },
    )


# ============================================================================
# KPI TREND CHART (pick any KPI and node, see its history)
# ============================================================================
st.divider()
st.subheader("📈 KPI Trend Explorer")

chart_col1, chart_col2 = st.columns(2)
with chart_col1:
    selected_node = st.selectbox("Node", sorted(data["node_id"].unique()))
with chart_col2:
    selected_kpi = st.selectbox(
        "KPI",
        sorted(data["kpi_name"].unique()),
        format_func=lambda k: config["kpis"].get(k, {}).get("display_name", k),
    )

kpi_history = data[(data["node_id"] == selected_node) & (data["kpi_name"] == selected_kpi)].sort_values("timestamp")
kpi_settings = config["kpis"][selected_kpi]

fig = go.Figure()
fig.add_trace(go.Scatter(
    x=kpi_history["timestamp"], y=kpi_history["value"],
    mode="lines", name=kpi_settings["display_name"], line=dict(color="#1f77b4"),
))
# Draw the warning/critical lines as horizontal reference lines, so you
# can visually see when the KPI crosses into worrying territory.
fig.add_hline(y=kpi_settings["warning_threshold"], line_dash="dash", line_color="orange",
              annotation_text="Warning")
fig.add_hline(y=kpi_settings["critical_threshold"], line_dash="dash", line_color="red",
              annotation_text="Critical")
fig.update_layout(
    title=f"{kpi_settings['display_name']} — {selected_node}",
    xaxis_title="Time", yaxis_title=f"Value ({kpi_settings['unit']})",
    height=400,
)
st.plotly_chart(fig, use_container_width=True)

st.caption("Built for Core KPIs Project1 — Phases 1-5 (data layer, anomaly detection, health scoring, prediction, dashboard)")
