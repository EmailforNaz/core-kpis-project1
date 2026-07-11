"""
mysql_data_source.py

WHAT IS THIS FILE FOR? (explained simply)
------------------------------------------
This is the "MySQL brand TV" that fits the SAME universal remote
control (base_data_source.py) as our CSV version. A real mobile
network generates THOUSANDS of KPI readings every few minutes, and a
simple CSV file would get too slow and too big to handle that. In
real life, this data lives in a proper database like MySQL instead.

Because this class follows the exact same "rulebook" (fetch_kpi_data,
fetch_latest_kpi_snapshot, save_kpi_data) as the CSV version, we can
switch from CSV to MySQL by changing ONE WORD in kpi_config.yaml
(from "csv" to "mysql") - no other code in the project has to change!

HOW TO ACTUALLY USE THIS FOR REAL:
1. Install the database driver:  pip install sqlalchemy pymysql
2. Fill in host/port/database/user/password in config/kpi_config.yaml
   (or better, use environment variables for the password - see below).
3. Make sure a table exists in MySQL that looks like this:
       CREATE TABLE kpi_measurements (
           id BIGINT AUTO_INCREMENT PRIMARY KEY,
           timestamp DATETIME NOT NULL,
           node_id VARCHAR(50) NOT NULL,
           kpi_name VARCHAR(100) NOT NULL,
           value DOUBLE NOT NULL,
           INDEX idx_kpi_time (kpi_name, timestamp)
       );
4. Set data_source.type to "mysql" in kpi_config.yaml, and you're done.
"""

import os
import pandas as pd

from src.data_layer.base_data_source import BaseKPIDataSource

# sqlalchemy is a popular Python tool that lets us "talk" to many
# different databases (MySQL, Postgres, etc.) using similar code.
# We import it INSIDE a try block, so that people who are only using
# the CSV version (and haven't installed sqlalchemy) don't get an
# error just from opening this file.
try:
    from sqlalchemy import create_engine, text
    SQLALCHEMY_AVAILABLE = True
except ImportError:
    SQLALCHEMY_AVAILABLE = False


class MySQLKPIDataSource(BaseKPIDataSource):
    """
    This class reads and writes KPI data using a real MySQL database.
    It follows all the same "rules" as CSVKPIDataSource, so the rest of
    the project (anomaly detection, health scoring, prediction) can use
    either one without knowing the difference.
    """

    def __init__(self, host, port, database, table, user, password=None):
        # We remember all the connection details we were given.
        self.host = host
        self.port = port
        self.database = database
        self.table = table
        self.user = user

        # SECURITY TIP: In a real deployment, NEVER hard-code a password
        # in a config file that gets checked into version control (Git).
        # Instead, we first look for an environment variable called
        # DB_PASSWORD. If it's not set, we fall back to whatever was
        # passed in (useful for local testing only).
        self.password = os.environ.get("DB_PASSWORD", password)

        if not SQLALCHEMY_AVAILABLE:
            # We stop here with a clear, friendly error message instead
            # of a confusing crash, if the required library is missing.
            raise ImportError(
                "To use MySQL, please install the needed tools first by "
                "running:  pip install sqlalchemy pymysql"
            )

        # Build the special "address string" (connection URL) that tells
        # sqlalchemy exactly how to reach our MySQL database.
        connection_url = (
            f"mysql+pymysql://{self.user}:{self.password}"
            f"@{self.host}:{self.port}/{self.database}"
        )

        # create_engine sets up a reusable "phone line" to the database.
        # We don't actually connect yet - that happens when we run a query.
        self.engine = create_engine(connection_url)

    def fetch_kpi_data(self, start_time=None, end_time=None, kpi_names=None):
        """
        Builds a SQL query (a question written in database language) to
        ask MySQL for the KPI rows we want, then returns them as a
        pandas table - exactly like the CSV version does.
        """
        # We start with a basic question: "give me everything."
        query = f"SELECT timestamp, node_id, kpi_name, value FROM {self.table} WHERE 1=1"

        # params is a safe way to plug in values without risking a
        # "SQL injection" security bug (never build queries with raw
        # text-mixing of user input - always use parameters instead).
        params = {}

        if start_time is not None:
            query += " AND timestamp >= :start_time"
            params["start_time"] = start_time

        if end_time is not None:
            query += " AND timestamp <= :end_time"
            params["end_time"] = end_time

        if kpi_names is not None:
            # Build a list of named placeholders like :kpi0, :kpi1, ...
            placeholders = [f":kpi{i}" for i in range(len(kpi_names))]
            query += f" AND kpi_name IN ({', '.join(placeholders)})"
            for i, name in enumerate(kpi_names):
                params[f"kpi{i}"] = name

        query += " ORDER BY timestamp ASC"

        # Run the query and get the results straight into a pandas table.
        with self.engine.connect() as connection:
            df = pd.read_sql(text(query), connection, params=params)

        return df

    def fetch_latest_kpi_snapshot(self, kpi_names=None):
        """
        Asks MySQL directly for just the latest row per (node, KPI) pair,
        using a database trick (a "subquery"), which is much faster than
        pulling ALL history and filtering it in Python.
        """
        query = f"""
            SELECT t1.timestamp, t1.node_id, t1.kpi_name, t1.value
            FROM {self.table} t1
            INNER JOIN (
                SELECT node_id, kpi_name, MAX(timestamp) AS max_time
                FROM {self.table}
                GROUP BY node_id, kpi_name
            ) t2
            ON t1.node_id = t2.node_id
            AND t1.kpi_name = t2.kpi_name
            AND t1.timestamp = t2.max_time
        """
        params = {}

        if kpi_names is not None:
            placeholders = [f":kpi{i}" for i in range(len(kpi_names))]
            query += f" WHERE t1.kpi_name IN ({', '.join(placeholders)})"
            for i, name in enumerate(kpi_names):
                params[f"kpi{i}"] = name

        with self.engine.connect() as connection:
            df = pd.read_sql(text(query), connection, params=params)

        return df

    def save_kpi_data(self, dataframe: pd.DataFrame):
        """
        Saves a table of KPI rows into the MySQL table.
        `if_exists="append"` means "add new rows" instead of erasing the
        table - just like the CSV version's append mode.
        """
        dataframe.to_sql(
            self.table,
            con=self.engine,
            if_exists="append",
            index=False,
        )
