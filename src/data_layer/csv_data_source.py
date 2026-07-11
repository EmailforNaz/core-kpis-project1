"""
csv_data_source.py

WHAT IS THIS FILE FOR? (explained simply)
------------------------------------------
This is the "CSV brand TV" that fits our universal remote control from
base_data_source.py. It knows how to read and write a CSV file (a
simple spreadsheet-like text file) to get and save KPI numbers.

A CSV file looks like this if you opened it in Notepad:
    timestamp,node_id,kpi_name,value
    2026-06-01 00:00:00,node_1,attach_success_rate,99.1
    2026-06-01 00:00:00,node_1,erab_drop_rate,0.3
    ...
Each line is one measurement. Simple and easy to read by humans too!
"""

import os
import pandas as pd

# We import our "rulebook" class so we can build on top of it.
from src.data_layer.base_data_source import BaseKPIDataSource


class CSVKPIDataSource(BaseKPIDataSource):
    """
    This class reads and writes KPI data using a CSV file on disk.
    It follows all the "rules" (functions) demanded by BaseKPIDataSource.
    """

    def __init__(self, file_path: str):
        # We remember WHERE the CSV file lives (its file path/address).
        self.file_path = file_path

    def fetch_kpi_data(self, start_time=None, end_time=None, kpi_names=None):
        """
        Reads the whole CSV file into a table (DataFrame), then trims it
        down based on any filters the caller asked for (a time window,
        or specific KPI names).
        """
        # If the file does not exist yet, we return an empty table
        # instead of crashing - this is called "graceful handling."
        if not os.path.exists(self.file_path):
            return pd.DataFrame(columns=["timestamp", "node_id", "kpi_name", "value"])

        # Read the CSV file from disk into a pandas table.
        df = pd.read_csv(self.file_path, parse_dates=["timestamp"])

        # If the caller gave us a start_time, throw away rows before it.
        if start_time is not None:
            df = df[df["timestamp"] >= pd.to_datetime(start_time)]

        # If the caller gave us an end_time, throw away rows after it.
        if end_time is not None:
            df = df[df["timestamp"] <= pd.to_datetime(end_time)]

        # If the caller only wants specific KPIs, keep just those rows.
        if kpi_names is not None:
            df = df[df["kpi_name"].isin(kpi_names)]

        # Sort rows so oldest measurements come first - easier to read.
        return df.sort_values("timestamp").reset_index(drop=True)

    def fetch_latest_kpi_snapshot(self, kpi_names=None):
        """
        Gets only the NEWEST row for each (node, KPI) combination.
        Example: for "attach_success_rate" on "node_1", we only want
        the single most recent measurement, not the whole history.
        """
        df = self.fetch_kpi_data(kpi_names=kpi_names)

        # If there is no data at all, just return the empty table.
        if df.empty:
            return df

        # groupby + idxmax finds the row with the LATEST timestamp
        # for every unique (node_id, kpi_name) pair.
        latest_index = df.groupby(["node_id", "kpi_name"])["timestamp"].idxmax()
        return df.loc[latest_index].sort_values(["node_id", "kpi_name"]).reset_index(drop=True)

    def save_kpi_data(self, dataframe: pd.DataFrame):
        """
        Saves a table of KPI data to the CSV file.
        If the file already exists, we ADD (append) the new rows instead
        of erasing what was already there - like adding new pages to a
        notebook instead of throwing the old pages away.
        """
        # Make sure the folder that should hold the CSV file actually
        # exists; if not, create it, so we never crash on a missing folder.
        folder = os.path.dirname(self.file_path)
        if folder and not os.path.exists(folder):
            os.makedirs(folder)

        file_already_exists = os.path.exists(self.file_path)

        # mode="a" means "append" (add to the end of the file).
        # header=not file_already_exists means: only write the column
        # titles (timestamp, node_id, ...) the FIRST time we create the
        # file - we don't want to repeat the titles every time we save.
        dataframe.to_csv(
            self.file_path,
            mode="a" if file_already_exists else "w",
            header=not file_already_exists,
            index=False,
        )
