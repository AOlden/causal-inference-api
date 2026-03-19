"""Pydantic models for API request/response."""

from pydantic import BaseModel, Field


class DatasetSummary(BaseModel):
    """Summary of an ingested dataset."""

    id: str
    filename: str
    rows: int
    columns: list[str]
    treatment: str = Field(..., description="Column name of the treatment variable")
    outcome: str = Field(
        ..., description="Column name of the dependent/outcome variable"
    )


class SelectionSpec(BaseModel):
    """Specification of which part of the data to use for causal inference."""

    treatment: str = Field(
        ..., description="Column name of the treatment variable (binary 0/1)"
    )
    outcome: str = Field(..., description="Column name of the outcome variable")
    common_causes: list[str] = Field(
        default_factory=list, description="Column names of confounders"
    )
    effect_modifiers: list[str] = Field(
        default_factory=list, description="Optional effect modifier columns"
    )


class CausalEstimate(BaseModel):
    """Result of a causal inference run."""

    estimate: float = Field(..., description="Estimated average treatment effect (ATE)")
    method: str = Field(
        ..., description="Method used (e.g. backdoor.propensity_score_matching)"
    )
    ci_lower: float | None = Field(
        None, description="Lower bound of 95% confidence interval"
    )
    ci_upper: float | None = Field(
        None, description="Upper bound of 95% confidence interval"
    )
    interpretation: str | None = None
