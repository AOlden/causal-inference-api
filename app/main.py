"""Causal inference API: ingest data, select variables, run causal inference."""

from fastapi import FastAPI

from app.routes import router

app = FastAPI(
    title="Causal Inference API",
    description="Upload a dataset and run causal inference (ATE) on selected treatment, outcome, and confounders.",
    version="0.1.0",
)


# mount the API router under the path "/api"
app.include_router(router, prefix="/api", tags=["api"])


# define root route that points to docs and API
@app.get("/")
async def root():
    return {
        "message": "Causal Inference API",
        "docs": "/docs",
        "api": "/api",
    }
