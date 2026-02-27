"""Causal inference using DoWhy (backdoor ATE)."""
import pandas as pd

from app.schemas import SelectionSpec


def run_ate(df: pd.DataFrame, spec: SelectionSpec) -> dict:
    """
    Estimate Average Treatment Effect (ATE) via backdoor adjustment.
    Uses propensity score matching when common_causes are given.
    """
    try:
        import dowhy
        from dowhy import CausalModel
    except ImportError:
        raise RuntimeError(
            "DoWhy is not installed. Install with: pip install dowhy"
        ) from None

    treatment = spec.treatment
    outcome = spec.outcome
    common_causes = spec.common_causes or []
    effect_modifiers = spec.effect_modifiers or []

    # Validate columns
    for col in [treatment, outcome] + common_causes + effect_modifiers:
        if col not in df.columns:
            raise ValueError(f"Column not found in data: {col}")

    # DoWhy expects a graph or common_causes; we use common_causes for backdoor
    model = CausalModel(
        data=df,
        treatment=treatment,
        outcome=outcome,
        common_causes=common_causes if common_causes else None,
        effect_modifiers=effect_modifiers if effect_modifiers else None,
    )
    identified_estimand = model.identify_effect(proceed_when_unidentifiable=True)
    method_name = (
        "backdoor.propensity_score_matching"
        if common_causes
        else "backdoor.linear_regression"
    )
    estimate = model.estimate_effect(identified_estimand, method_name=method_name)

    return {
        "estimate": float(estimate.value),
        "method": str(getattr(estimate, "method_name", method_name)),
        "interpretation": (
            f"Average treatment effect of '{treatment}' on '{outcome}' "
            f"is {estimate.value:.4f} (units of outcome)."
        ),
    }
