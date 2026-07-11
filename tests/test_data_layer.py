"""
test_data_layer.py

WHAT IS THIS FILE FOR? (explained simply)
------------------------------------------
This file is like a checklist a teacher uses to grade homework. Every
function starting with "test_" is one "question" that either PASSES
(the code did the right thing) or FAILS (something is broken).

Why do this? Imagine we later change the CSV code to make it faster,
but we accidentally break it. If we run these tests, we'll immediately
see a red FAIL message, instead of discovering the bug days later when
a real engineer is confused why their dashboard shows wrong numbers.

Run these tests anytime with:   python -m pytest tests/
"""

import os
import shutil
import pandas as pd
import pytest

from src.data_layer.csv_data_source import CSVKPIDataSource


# A "fixture" is a helper that PREPARES something before each test runs,
# and CLEANS UP after. Here, we create a temporary, throw-away CSV file
# so our tests never touch the real project data.
@pytest.fixture
def temp_csv_source(tmp_path):
    file_path = tmp_path / "test_kpi_data.csv"
    yield CSVKPIDataSource(file_path=str(file_path))
    # Cleanup happens automatically because tmp_path is temporary.


def test_save_and_fetch_roundtrip(temp_csv_source):
    """
    CHECK: if we SAVE some data, can we FETCH the exact same data back?
    This is the most basic promise a data source must keep.
    """
    sample_data = pd.DataFrame({
        "timestamp": pd.to_datetime(["2026-06-01 00:00:00", "2026-06-01 00:15:00"]),
        "node_id": ["node_1", "node_1"],
        "kpi_name": ["attach_success_rate", "attach_success_rate"],
        "value": [99.1, 98.9],
    })

    temp_csv_source.save_kpi_data(sample_data)
    fetched_data = temp_csv_source.fetch_kpi_data()

    # We expect to get back exactly 2 rows, same as we saved.
    assert len(fetched_data) == 2
    # We expect the values to match exactly what we put in.
    assert list(fetched_data["value"]) == [99.1, 98.9]


def test_fetch_with_empty_file_returns_empty_table(temp_csv_source):
    """
    CHECK: if the CSV file doesn't exist yet (brand new project), we
    should get back an EMPTY table, not a crash.
    """
    result = temp_csv_source.fetch_kpi_data()
    assert result.empty


def test_fetch_latest_snapshot_returns_only_newest_row(temp_csv_source):
    """
    CHECK: fetch_latest_kpi_snapshot should only give us the MOST
    RECENT reading for each KPI, not every historical reading.
    """
    sample_data = pd.DataFrame({
        "timestamp": pd.to_datetime([
            "2026-06-01 00:00:00", "2026-06-01 00:15:00", "2026-06-01 00:30:00"
        ]),
        "node_id": ["node_1", "node_1", "node_1"],
        "kpi_name": ["attach_success_rate"] * 3,
        "value": [99.1, 98.9, 99.3],
    })
    temp_csv_source.save_kpi_data(sample_data)

    latest = temp_csv_source.fetch_latest_kpi_snapshot()

    # Only ONE row should come back (the newest timestamp).
    assert len(latest) == 1
    # And its value should be the LAST one we saved (99.3).
    assert latest.iloc[0]["value"] == 99.3


def test_kpi_name_filter_works(temp_csv_source):
    """
    CHECK: if we ask for just one specific KPI, we should NOT get rows
    belonging to a different KPI mixed in.
    """
    sample_data = pd.DataFrame({
        "timestamp": pd.to_datetime(["2026-06-01 00:00:00", "2026-06-01 00:00:00"]),
        "node_id": ["node_1", "node_1"],
        "kpi_name": ["attach_success_rate", "erab_drop_rate"],
        "value": [99.1, 0.5],
    })
    temp_csv_source.save_kpi_data(sample_data)

    filtered = temp_csv_source.fetch_kpi_data(kpi_names=["attach_success_rate"])

    assert len(filtered) == 1
    assert filtered.iloc[0]["kpi_name"] == "attach_success_rate"
