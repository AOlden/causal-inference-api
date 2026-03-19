"""Dataset ingestion and storage."""

import io
import uuid
from pathlib import Path

import pandas as pd

# In-memory store: dataset_id -> (filename, DataFrame, treatment, outcome)
_datasets: dict[str, tuple[str, pd.DataFrame, str, str]] = {}


def ingest_upload(
    content: bytes,
    filename: str,
    treatment: str,
    outcome: str,
) -> str:
    """Ingest uploaded file (CSV or Parquet) with treatment and outcome column names. Returns dataset id."""
    dataset_id = str(uuid.uuid4())
    suffix = Path(filename).suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(io.BytesIO(content))
    elif suffix in (".parquet", ".pq"):
        df = pd.read_parquet(io.BytesIO(content))
    else:
        raise ValueError(f"Unsupported format: {suffix}. Use .csv or .parquet")
    for col_name, role in [(treatment, "treatment"), (outcome, "outcome")]:
        if col_name not in df.columns:
            raise ValueError(
                f"Column '{col_name}' not found in data (columns: {list(df.columns)})"
            )
    _datasets[dataset_id] = (filename, df, treatment, outcome)
    return dataset_id


def get_dataframe(dataset_id: str) -> pd.DataFrame:
    """Return the DataFrame for a dataset id. Raises KeyError if not found."""
    if dataset_id not in _datasets:
        raise KeyError(f"Dataset not found: {dataset_id}")
    return _datasets[dataset_id][1].copy()


def get_treatment_outcome(dataset_id: str) -> tuple[str, str]:
    """Return (treatment, outcome) column names for a dataset. Raises KeyError if not found."""
    if dataset_id not in _datasets:
        raise KeyError(f"Dataset not found: {dataset_id}")
    _, _, treatment, outcome = _datasets[dataset_id]
    return treatment, outcome


def get_summary(dataset_id: str) -> dict:
    """Return summary (filename, rows, columns, treatment, outcome) for a dataset."""
    if dataset_id not in _datasets:
        raise KeyError(f"Dataset not found: {dataset_id}")
    filename, df, treatment, outcome = _datasets[dataset_id]
    return {
        "id": dataset_id,
        "filename": filename,
        "rows": len(df),
        "columns": list(df.columns),
        "treatment": treatment,
        "outcome": outcome,
    }


def list_datasets() -> list[dict]:
    """List all ingested datasets."""
    return [get_summary(did) for did in _datasets]
