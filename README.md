# causal-inference-ai
Personal project using an API for causal analysis

## Usage
- **Ingest a dataset:** `POST /api/datasets` with form fields: `file` (CSV/Parquet), `treatment` (column name), `outcome` (dependent variable column name).
- **Run causal inference:** `POST /api/datasets/{id}/causal` with a JSON body specifying treatment, outcome, and optional `common_causes`.
- Example: `python scripts/call_api.py --csv data.csv --treatment treatment --outcome outcome`

## Tests
Use a virtualenv (recommended on macOS with Homebrew Python), install dev dependencies, then run pytest:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
pytest
```

Skip slower DoWhy integration smoke tests:

```bash
pytest -m "not slow"
```
