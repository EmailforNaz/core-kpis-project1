"""
alerting.py

WHAT IS THIS FILE FOR? (explained simply)
------------------------------------------
Detecting a problem is only half the job - someone actually needs to
GET NOTIFIED about it. This file takes the "critical" and "warning"
results from Phase 2 (anomalies) and Phase 4 (predictions) and turns
them into real alert notifications.

Right now, alerts are sent to:
  1. The console/terminal (so you see them immediately while testing)
  2. A log file (data/alerts.log) - a permanent, searchable history of
     every alert ever raised, like a diary of network problems

We also build a clean, ready-to-fill-in "notifier" structure, so when
you're ready to hook this into REAL email, SMS, or Slack notifications
for your live NOC team, you only need to fill in ONE function -
everything else in the project stays exactly the same.
"""

import os
from datetime import datetime

import pandas as pd


class AlertManager:
    """
    Collects alerts from anomaly detection and prediction results, logs
    them, and sends them out through whichever "notifier" functions
    you've registered (console printing is on by default).
    """

    def __init__(self, log_file_path: str = "data/alerts.log"):
        self.log_file_path = log_file_path

        # A list of "notifier" functions - each one takes a single
        # alert dictionary and does something with it (print it, email
        # it, send a Slack message, etc). We start with just the
        # built-in console notifier turned on.
        self.notifiers = [self._console_notifier]

    def add_notifier(self, notifier_function):
        """
        Registers an EXTRA way to send alerts, on top of the console
        and log file. `notifier_function` must be a function that takes
        one alert dictionary as its only argument.

        EXAMPLE for hooking up real email later (fill in with your own
        mail server details when ready):

            def email_notifier(alert):
                import smtplib
                from email.message import EmailMessage
                msg = EmailMessage()
                msg["Subject"] = f"[{alert['severity'].upper()}] KPI Alert"
                msg["From"] = "noc-alerts@yourcompany.com"
                msg["To"] = "noc-team@yourcompany.com"
                msg.set_content(alert["message"])
                with smtplib.SMTP("smtp.yourcompany.com") as server:
                    server.send_message(msg)

            alert_manager.add_notifier(email_notifier)

        From that point on, EVERY alert automatically also gets emailed
        - no other code in the project needs to change.
        """
        self.notifiers.append(notifier_function)

    def _console_notifier(self, alert: dict):
        """The default, always-on notifier: just prints the alert clearly to the screen."""
        icon = "🔴" if alert["severity"] == "critical" else "🟠"
        print(f"{icon} [{alert['severity'].upper()}] {alert['timestamp']} — {alert['message']}")

    def _write_to_log_file(self, alert: dict):
        """
        Appends the alert as one line to a permanent log file, so we
        keep a full history of every alert ever raised - useful for
        later reviewing "how often did this KPI act up last month?"
        """
        folder = os.path.dirname(self.log_file_path)
        if folder and not os.path.exists(folder):
            os.makedirs(folder)

        with open(self.log_file_path, "a") as log_file:
            log_file.write(f"{alert['timestamp']} | {alert['severity'].upper()} | {alert['source']} | {alert['message']}\n")

    def _send_alert(self, alert: dict):
        """Sends ONE alert through the log file AND every registered notifier."""
        self._write_to_log_file(alert)
        for notifier in self.notifiers:
            notifier(alert)

    def process_anomaly_results(self, analyzed_data: pd.DataFrame):
        """
        Looks through Phase 2's anomaly detection results and sends an
        alert for every row that is "warning" or "critical."
        """
        problem_rows = analyzed_data[analyzed_data["final_severity"].isin(["warning", "critical"])]

        for _, row in problem_rows.iterrows():
            alert = {
                "timestamp": row["timestamp"],
                "severity": row["final_severity"],
                "source": "anomaly_detection",
                "message": f"{row['kpi_name']} on {row['node_id']} — {row['reason']}",
            }
            self._send_alert(alert)

    def process_predicted_alerts(self, predicted_alerts: pd.DataFrame):
        """
        Looks through Phase 4's predicted degradation alerts and sends
        a notification for each one - these are "heads up, before it
        even happens" alerts, which is exactly the kind of early
        warning a NOC team wants.
        """
        for _, row in predicted_alerts.iterrows():
            alert = {
                "timestamp": datetime.now(),
                "severity": row["predicted_severity"],
                "source": "prediction",
                "message": row["alert_message"],
            }
            self._send_alert(alert)
