"""
data_source_factory.py

WHAT IS THIS FILE FOR? (explained simply)
------------------------------------------
Think of this like a vending machine. You press a button ("csv" or
"mysql"), and the machine hands you the right snack (the right data
source object), all set up and ready to use. You don't need to know
HOW the snack was made inside the machine - you just get what you asked
for.

This is the ONLY place in the whole project that needs to know about
BOTH the CSV and MySQL classes. Every other part of our program (the
anomaly detector, health scorer, predictor, dashboard) just asks this
factory for "the data source" and uses it - they never care if it's
secretly CSV or MySQL underneath. This is what makes swapping data
sources later so easy and safe.
"""

import yaml

from src.data_layer.csv_data_source import CSVKPIDataSource
from src.data_layer.mysql_data_source import MySQLKPIDataSource


def load_config(config_path: str = "config/kpi_config.yaml") -> dict:
    """
    Opens our settings file (kpi_config.yaml) and turns it into a
    Python dictionary (a set of labeled boxes) that the rest of the
    code can easily read values from.
    """
    with open(config_path, "r") as file:
        # yaml.safe_load reads the YAML text and converts it into
        # normal Python data (dictionaries, lists, numbers, text).
        config = yaml.safe_load(file)
    return config


def get_data_source(config: dict = None, config_path: str = "config/kpi_config.yaml"):
    """
    Looks at the "data_source.type" setting in our config file and
    returns the matching, ready-to-use data source object.

    config: you can pass an already-loaded config dictionary, OR
    config_path: or just give a file path and we'll load it ourselves.
    """
    if config is None:
        config = load_config(config_path)

    # Read which "brand" of data source the settings file asks for.
    source_type = config["data_source"]["type"].lower()

    if source_type == "csv":
        csv_settings = config["data_source"]["csv"]
        return CSVKPIDataSource(file_path=csv_settings["file_path"])

    elif source_type == "mysql":
        mysql_settings = config["data_source"]["mysql"]
        return MySQLKPIDataSource(
            host=mysql_settings["host"],
            port=mysql_settings["port"],
            database=mysql_settings["database"],
            table=mysql_settings["table"],
            user=mysql_settings["user"],
            password=mysql_settings.get("password"),
        )

    else:
        # If someone typos the config (e.g. writes "mysqll"), we fail
        # loudly and clearly instead of silently doing the wrong thing.
        raise ValueError(
            f"Unknown data_source type: '{source_type}'. "
            f"Please use 'csv' or 'mysql' in kpi_config.yaml."
        )
