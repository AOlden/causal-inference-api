#!/usr/bin/env python3
"""
Call the Causal Inference API: upload a CSV and run ATE.
Usage:
  # Start the API first (in another terminal):
  #   uvicorn app.main:app --reload --host 127.0.0.1 --port 8000

  python scripts/call_api.py [--csv path/to/data.csv] [--base-url http://127.0.0.1:8000]
"""

import argparse
import json
import sys
from pathlib import Path

import requests

# Default CSV: use generated test data in project root if present
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CSV = PROJECT_ROOT / "causal_test_data.csv"
DEFAULT_BASE_URL = "http://127.0.0.1:8000"


def main():
    parser = argparse.ArgumentParser(description="Call Causal Inference API")
    parser.add_argument(
        "--csv", type=Path, default=DEFAULT_CSV, help="Path to CSV (or Parquet)"
    )
    parser.add_argument(
        "--treatment", type=str, default="treatment", help="Treatment column name"
    )
    parser.add_argument(
        "--outcome", type=str, default="outcome", help="Dependent/outcome column name"
    )
    parser.add_argument(
        "--common-causes",
        "--common_causes",
        type=str,
        default="",
        help="Comma-separated confounder column names (optional). Default: none.",
    )
    parser.add_argument(
        "--base-url",
        "--base_url",
        type=str,
        dest="base_url",
        default=DEFAULT_BASE_URL,
        help="API base URL",
    )
    args = parser.parse_args()

    if not args.csv.exists():
        print(f"File not found: {args.csv}", file=sys.stderr)
        print(
            "Generate one with: python scripts/generate_fake_data.py --out causal_test_data.csv",
            file=sys.stderr,
        )
        sys.exit(1)

    base = args.base_url.rstrip("/")
    path = args.csv

    # 1) Upload (treatment and outcome required)
    print(
        "Uploading",
        path.name,
        "with treatment=%r, outcome=%r ..." % (args.treatment, args.outcome),
    )
    with open(path, "rb") as f:
        r = requests.post(
            f"{base}/api/datasets",
            data={"treatment": args.treatment, "outcome": args.outcome},
            files={"file": (path.name, f)},
            timeout=30,
        )
    r.raise_for_status()
    summary = r.json()
    dataset_id = summary["id"]
    treatment = summary["treatment"]
    outcome = summary["outcome"]
    print("Uploaded:", json.dumps(summary, indent=2))

    # 2) Run causal inference (use stored treatment/outcome; optional common_causes)
    common_causes = [c.strip() for c in args.common_causes.split(",") if c.strip()]
    print("\nRunning causal inference ...")
    spec = {
        "treatment": treatment,
        "outcome": outcome,
        "common_causes": common_causes,
        "effect_modifiers": [],
    }
    r = requests.post(
        f"{base}/api/datasets/{dataset_id}/causal",
        json=spec,
        timeout=120,
    )
    r.raise_for_status()
    result = r.json()
    print("Result:", json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
