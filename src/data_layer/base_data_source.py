"""
base_data_source.py

WHAT IS THIS FILE FOR? (explained simply)
------------------------------------------
Imagine you have a toy remote control. It does not matter if the TV
behind it is a Samsung or an LG - the remote still has the same buttons:
"power", "volume up", "channel up". The BUTTONS are the same, even
though the TV BRAND changes.

This file creates the "remote control buttons" (called an interface, or
"Abstract Base Class") for getting KPI data. Today, the "TV brand" is a
CSV file. Tomorrow, it might be a MySQL database. As long as both
"brands" have the SAME buttons (methods), the rest of our program does
not care which one is actually plugged in. This is why we can switch
from CSV to MySQL later WITHOUT rewriting the anomaly detection, health
scoring, or prediction code.
"""

# We import ABC and abstractmethod - these are Python's built-in tools
# for creating a "rulebook" class that other classes must follow.
from abc import ABC, abstractmethod

# pandas is a very popular Python library for working with tables of data
# (rows and columns), kind of like Excel but inside Python code.
import pandas as pd


class BaseKPIDataSource(ABC):
    """
    This is the "rulebook" class. It does not fetch any real data itself.
    It just says: "Any data source MUST have these functions."
    Every real data source (CSV, MySQL, etc.) will be built ON TOP of this
    rulebook, and must fill in these functions with real, working code.
    """

    @abstractmethod
    def fetch_kpi_data(self, start_time=None, end_time=None, kpi_names=None):
        """
        This function's JOB: go get KPI rows of data and hand them back
        as a pandas DataFrame (a table), with at least these columns:
            timestamp   -> when the measurement was taken
            node_id     -> which core network node/site it came from
            kpi_name    -> which of the 15 KPIs this row is about
            value       -> the actual number measured

        start_time / end_time: optional filters, so we can ask
            "just give me last week's data" instead of everything.
        kpi_names: optional filter, so we can ask
            "just give me the Attach Success Rate KPI" instead of all 15.

        Because this is marked @abstractmethod, Python will REFUSE to let
        anyone create a data source class that forgets to write this
        function. This protects us from silly mistakes later.
        """
        pass

    @abstractmethod
    def fetch_latest_kpi_snapshot(self, kpi_names=None):
        """
        This function's JOB: get just the MOST RECENT value for each KPI
        (like checking today's temperature instead of the whole month's
        weather history). This is what a live dashboard would call every
        few minutes to refresh itself.
        """
        pass

    @abstractmethod
    def save_kpi_data(self, dataframe: pd.DataFrame):
        """
        This function's JOB: take a table of KPI data (a DataFrame) and
        SAVE it into wherever this data source keeps its data (a CSV
        file, or a MySQL table). Used mainly by our data simulator to
        write fake practice data, or by a live feed to store new
        measurements as they arrive.
        """
        pass
