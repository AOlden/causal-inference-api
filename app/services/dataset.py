"""Dataset ingestion and storage."""
import io
import uuid
from pathlib import Path

import pandas as pd

# In-memory store: dataset_id -> (filename, DataFrame)
_datasets: dict[str, tuple[str, pd.DataFrame]] = {}


def ingest_upload(content: bytes, filename: str) -> str:
    """Ingest uploaded file (CSV or Parquet), store in memory, return dataset id."""
    dataset_id = str(uuid.uuid4())
    suffix = Path(filename).suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(io.BytesIO(content))
    elif suffix in (".parquet", ".pq"):
        df = pd.read_parquet(io.BytesIO(content))
    else:
        raise ValueError(f"Unsupported format: {suffix}. Use .csv or .parquet")
    _datasets[dataset_id] = (filename, df)
    return dataset_id


def get_dataframe(dataset_id: str) -> pd.DataFrame:
    """Return the DataFrame for a dataset id. Raises KeyError if not found."""
    if dataset_id not in _datasets:
        raise KeyError(f"Dataset not found: {dataset_id}")
    return _datasets[dataset_id][1].copy()


def get_summary(dataset_id: str) -> dict:
    """Return summary (filename, rows, columns) for a dataset."""
    if dataset_id not in _datasets:
        raise KeyError(f"Dataset not found: {dataset_id}")
    filename, df = _datasets[dataset_id]
    return {
        "id": dataset_id,
        "filename": filename,
        "rows": len(df),
        "columns": list(df.columns),
    }


def list_datasets() -> list[dict]:
    """List all ingested datasets."""
    return [get_summary(did) for did in _datasets]
