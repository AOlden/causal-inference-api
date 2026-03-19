"""Smoke tests for Pydantic request/response models."""

from app.schemas import CausalEstimate, DatasetSummary, SelectionSpec


def test_selection_spec_defaults() -> None:
    spec = SelectionSpec(treatment="T", outcome="Y")
    assert spec.common_causes == []
    assert spec.effect_modifiers == []


def test_dataset_summary_roundtrip() -> None:
    s = DatasetSummary(
        id="abc",
        filename="f.csv",
        rows=10,
        columns=["a", "b"],
        treatment="a",
        outcome="b",
    )
    assert s.model_dump()["rows"] == 10


def test_causal_estimate_optional_ci() -> None:
    e = CausalEstimate(estimate=0.5, method="backdoor.linear_regression")
    assert e.ci_lower is None
    assert e.ci_upper is None
