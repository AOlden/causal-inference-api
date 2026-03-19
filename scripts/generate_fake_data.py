#!/usr/bin/env python3
"""
Generate a synthetic dataset compatible with the Causal Inference API.
Output: CSV with treatment (0/1), outcome, and confounders (age, income, education).
Usage: python scripts/generate_fake_data.py [--rows 1000] [--out data.csv]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from faker import Faker

# Add project root so `app` can be imported if needed
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def generate_causal_dataset(n_rows: int = 1000, seed: int | None = 42) -> pd.DataFrame:
    """
    Generate data with a causal structure:
    - Confounders (age, income, education) influence both treatment and outcome.
    - Treatment (binary) has a true effect on outcome.
    """
    rng = np.random.default_rng(seed)
    fake = Faker(seed)
    Faker.seed(seed)

    # Confounders
    age = rng.integers(18, 70, size=n_rows)
    education_years = rng.integers(8, 20, size=n_rows)
    # Income correlated with education and age (confounder)
    income = (
        20_000
        + education_years * 3_000
        + age * 500
        + rng.normal(0, 10_000, size=n_rows)
    ).clip(15_000, 150_000)

    # Treatment: higher income/education more likely to get treatment (selection bias)
    treatment_logit = -2 + 0.00002 * income + 0.1 * education_years + 0.02 * age
    treatment_prob = 1 / (1 + np.exp(-treatment_logit))
    treatment = (rng.random(size=n_rows) < treatment_prob).astype(int)

    # Outcome: depends on treatment (true effect) and confounders
    # True ATE = 5 (treatment adds 5 units on average)
    outcome = (
        50
        + 5 * treatment  # causal effect
        + 0.3 * age
        + 0.0003 * income
        + 2 * education_years
        + rng.normal(0, 8, size=n_rows)
    )

    # Faker-generated columns (realistic labels)
    name = [fake.name() for _ in range(n_rows)]
    city = [fake.city() for _ in range(n_rows)]

    return pd.DataFrame(
        {
            "name": name,
            "city": city,
            "treatment": treatment,
            "outcome": outcome,
            "age": age,
            "income": np.round(income, 2),
            "education_years": education_years,
        }
    )


def main():
    parser = argparse.ArgumentParser(
        description="Generate fake dataset for causal inference API"
    )
    parser.add_argument("--rows", type=int, default=1000, help="Number of rows")
    parser.add_argument("--out", type=str, default="data.csv", help="Output CSV path")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    df = generate_causal_dataset(n_rows=args.rows, seed=args.seed)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df)} rows to {out_path}")
    print("Columns:", list(df.columns))
    print("\nUse with the API:")
    print("  treatment  -> treatment column (0/1)")
    print("  outcome    -> outcome column")
    print("  common_causes -> ['age', 'income', 'education_years']")


if __name__ == "__main__":
    main()
