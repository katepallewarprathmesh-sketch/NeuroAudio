"""The published evidence table must stay traceable to the artefacts."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from tools.export_evidence import ROOT, rows, sql


@pytest.fixture(scope="module")
def table():
    return rows()


def test_every_row_names_an_artefact_that_exists(table):
    missing = sorted({r["artefact"] for r in table
                      if not (ROOT / r["artefact"]).exists()})
    assert not missing, f"rows point at artefacts that are gone: {missing}"


def test_metrics_are_unique_because_the_table_keys_on_them(table):
    metrics = [r["metric"] for r in table]
    assert len(metrics) == len(set(metrics))


def test_values_are_finite_numbers(table):
    for r in table:
        assert isinstance(r["value"], float)
        assert math.isfinite(r["value"])


def test_units_are_a_small_controlled_vocabulary(table):
    allowed = {"accuracy", "fraction", "events", "synapses", "ms", "bytes",
               "samples_per_s", "updates", "neurons", "cores"}
    assert {r["unit"] for r in table} <= allowed


def test_sql_upserts_rather_than_appending(table):
    statement = sql(table)
    assert statement.count("on conflict (metric) do update") == 1
    assert statement.count("(") >= len(table)
    assert "delete from" not in statement.lower()


def test_sql_escapes_quotes():
    statement = sql([{"metric": "it's", "value": 1.0, "unit": "ms",
                      "artefact": "runs/x.json"}])
    assert "'it''s'" in statement


def test_artefacts_are_relative_paths(table):
    for r in table:
        p = Path(r["artefact"])
        assert not p.is_absolute()
        assert p.parts[0] == "runs"
