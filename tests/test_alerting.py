"""
test_alerting.py

WHAT IS THIS FILE FOR? (explained simply)
------------------------------------------
Checks that our alert manager (Phase 5) actually:
  - Writes every alert to the log file
  - Only alerts on warning/critical rows, not normal ones
  - Correctly calls any EXTRA notifier functions we register (this is
    what proves the "easy to hook up real email/SMS later" design
    actually works)

Run with:   python -m pytest tests/
"""

import os
import pandas as pd

from src.dashboard.alerting import AlertManager


def test_process_anomaly_results_writes_to_log(tmp_path):
    """Critical/warning anomaly rows should end up written into the log file."""
    log_file = str(tmp_path / "test_alerts.log")
    manager = AlertManager(log_file_path=log_file)

    fake_results = pd.DataFrame({
        "timestamp": pd.to_datetime(["2026-06-01 00:00:00"]),
        "node_id": ["node_1"],
        "kpi_name": ["attach_success_rate"],
        "final_severity": ["critical"],
        "reason": ["value 90.0%, below critical line"],
    })

    manager.process_anomaly_results(fake_results)

    assert os.path.exists(log_file)
    with open(log_file) as f:
        content = f.read()
    assert "CRITICAL" in content
    assert "attach_success_rate" in content


def test_normal_severity_rows_are_not_alerted(tmp_path):
    """Rows marked 'normal' should NOT generate any alert or log entry."""
    log_file = str(tmp_path / "test_alerts.log")
    manager = AlertManager(log_file_path=log_file)

    fake_results = pd.DataFrame({
        "timestamp": pd.to_datetime(["2026-06-01 00:00:00"]),
        "node_id": ["node_1"],
        "kpi_name": ["attach_success_rate"],
        "final_severity": ["normal"],
        "reason": ["value 99.0%, within healthy range"],
    })

    manager.process_anomaly_results(fake_results)

    # Since there was nothing to alert on, the log file should never
    # even get created.
    assert not os.path.exists(log_file)


def test_custom_notifier_gets_called(tmp_path):
    """
    Confirms that registering an extra notifier (like our documented
    email_notifier example) actually gets triggered for every alert -
    this is the mechanism that makes it easy to add real notifications
    later without changing any other code.
    """
    log_file = str(tmp_path / "test_alerts.log")
    manager = AlertManager(log_file_path=log_file)

    received_alerts = []
    manager.add_notifier(lambda alert: received_alerts.append(alert))

    fake_results = pd.DataFrame({
        "timestamp": pd.to_datetime(["2026-06-01 00:00:00", "2026-06-01 00:15:00"]),
        "node_id": ["node_1", "node_2"],
        "kpi_name": ["attach_success_rate", "erab_drop_rate"],
        "final_severity": ["critical", "warning"],
        "reason": ["reason A", "reason B"],
    })

    manager.process_anomaly_results(fake_results)

    assert len(received_alerts) == 2
    assert received_alerts[0]["severity"] == "critical"
    assert received_alerts[1]["severity"] == "warning"


def test_process_predicted_alerts_writes_to_log(tmp_path):
    """Predicted degradation alerts (Phase 4 output) should also get logged correctly."""
    log_file = str(tmp_path / "test_alerts.log")
    manager = AlertManager(log_file_path=log_file)

    fake_predicted_alerts = pd.DataFrame({
        "node_id": ["node_1"],
        "kpi_name": ["attach_success_rate"],
        "horizon_hours": [4],
        "predicted_value": [91.2],
        "predicted_severity": ["critical"],
        "alert_message": ["[CRITICAL] In ~4h, attach_success_rate on node_1 is predicted to reach 91.2"],
    })

    manager.process_predicted_alerts(fake_predicted_alerts)

    with open(log_file) as f:
        content = f.read()
    assert "CRITICAL" in content
    assert "prediction" in content
