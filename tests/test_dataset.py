"""Unit tests for dataset ingestion and storage."""

import io

import pandas as pd
import pytest

from app.services.dataset import (
    get_dataframe,
    get_summary,
    get_treatment_outcome,
    ingest_upload,
    list_datasets,
)


def test_ingest_csv_returns_id_and_stores_dataframe() -> None:
    csv = b"treatment,outcome,x\n0,1.0,10\n1,2.0,20\n"
    did = ingest_upload(csv, "trial.csv", treatment="treatment", outcome="outcome")
    assert len(did) == 36  # UUID string
    df = get_dataframe(did)
    assert list(df.columns) == ["treatment", "outcome", "x"]
    assert len(df) == 2


def test_ingest_parquet_roundtrip() -> None:
    buf = io.BytesIO()
    pd.DataFrame({"t": [0, 1], "y": [3.0, 4.0]}).to_parquet(buf, index=False)
    did = ingest_upload(buf.getvalue(), "d.pq", treatment="t", outcome="y")
    df = get_dataframe(did)
    assert df["t"].tolist() == [0, 1]


def test_ingest_rejects_unknown_extension() -> None:
    with pytest.raises(ValueError, match="Unsupported format"):
        ingest_upload(b"{}", "data.json", treatment="a", outcome="b")


def test_ingest_requires_treatment_and_outcome_columns() -> None:
    csv = b"a,b\n1,2\n"
    with pytest.raises(ValueError, match="not found"):
        ingest_upload(csv, "x.csv", treatment="missing", outcome="b")
    with pytest.raises(ValueError, match="not found"):
        ingest_upload(csv, "x.csv", treatment="a", outcome="missing")


def test_get_summary_and_list_datasets() -> None:
    did = ingest_upload(b"x,y\n0,1\n", "one.csv", treatment="x", outcome="y")
    summary = get_summary(did)
    assert summary["id"] == did
    assert summary["filename"] == "one.csv"
    assert summary["rows"] == 1
    assert summary["columns"] == ["x", "y"]
    assert summary["treatment"] == "x"
    assert summary["outcome"] == "y"
    listed = list_datasets()
    assert len(listed) == 1
    assert listed[0]["id"] == did


def test_get_dataframe_unknown_id() -> None:
    with pytest.raises(KeyError):
        get_dataframe("00000000-0000-0000-0000-000000000000")


def test_get_treatment_outcome_matches_ingest() -> None:
    did = ingest_upload(b"a,b\n0,1\n", "f.csv", treatment="a", outcome="b")
    assert get_treatment_outcome(did) == ("a", "b")


def test_get_treatment_outcome_unknown_id() -> None:
    with pytest.raises(KeyError):
        get_treatment_outcome("00000000-0000-0000-0000-000000000000")
