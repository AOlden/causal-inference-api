"""Tests for causal estimation helpers."""

import numpy as np
import pandas as pd
import pytest

from app.schemas import SelectionSpec
from app.services.causal import run_ate


def test_run_ate_rejects_unknown_column() -> None:
    df = pd.DataFrame({"T": [0, 1], "Y": [1.0, 2.0]})
    spec = SelectionSpec(treatment="T", outcome="Y", common_causes=["Z"])
    with pytest.raises(ValueError, match="not found"):
        run_ate(df, spec)


@pytest.mark.slow
def test_run_ate_linear_regression_smoke() -> None:
    """End-to-end DoWhy call on tiny synthetic data (may take a few seconds)."""
    rng = np.random.default_rng(42)
    n = 80
    x = rng.normal(size=n)
    t = (rng.random(n) > 0.5).astype(int)
    y = 0.5 * t + 0.3 * x + rng.normal(scale=0.1, size=n)
    df = pd.DataFrame({"T": t, "Y": y, "X": x})
    spec = SelectionSpec(treatment="T", outcome="Y", common_causes=["X"])
    out = run_ate(df, spec)
    assert "estimate" in out
    assert isinstance(out["estimate"], float)
    assert out["method"]
