"""API routes for datasets and causal inference."""

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.schemas import CausalEstimate, DatasetSummary, SelectionSpec
from app.services import (
    get_dataframe,
    get_summary,
    ingest_upload,
    list_datasets,
    run_ate,
)

router = APIRouter()


# decorator tells FastAPI to use DatasetSummary on response to function below
@router.post("/datasets", response_model=DatasetSummary)
async def upload_dataset(
    file: UploadFile = File(...),
    treatment: str = Form(
        ..., description="Column name of the treatment variable (e.g. binary 0/1)"
    ),
    outcome: str = Form(
        ..., description="Column name of the dependent/outcome variable"
    ),
):
    """Upload a CSV or Parquet file with treatment and outcome column names. Returns dataset id and summary."""
    content = await file.read()  # pause function until file.read() finishes
    if not content:
        raise HTTPException(status_code=400, detail="Empty file")
    try:
        dataset_id = ingest_upload(
            content, file.filename or "data.csv", treatment=treatment, outcome=outcome
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return get_summary(dataset_id)


@router.get("/datasets", response_model=list[DatasetSummary])
async def list_uploaded_datasets():
    """List all ingested datasets."""
    return list_datasets()


@router.get("/datasets/{dataset_id}", response_model=DatasetSummary)
async def get_dataset(dataset_id: str):
    """Get summary for a dataset by id."""
    try:
        return get_summary(dataset_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Dataset not found") from None


@router.post("/datasets/{dataset_id}/causal", response_model=CausalEstimate)
async def run_causal_inference(dataset_id: str, spec: SelectionSpec):
    """
    Run causal inference on the selected columns of the dataset.
    Specify treatment (binary), outcome, and optional common_causes (confounders).
    """
    try:
        df = get_dataframe(dataset_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Dataset not found") from None
    try:
        result = run_ate(df, spec)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    return CausalEstimate(**result)
