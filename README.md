# causal-inference-ai
Personal project exploring the use of AI tools to support causal analysis

## Usage
- **Ingest a dataset:** `POST /api/datasets` with form fields: `file` (CSV/Parquet), `treatment` (column name), `outcome` (dependent variable column name).
- **Run causal inference:** `POST /api/datasets/{id}/causal` with a JSON body specifying treatment, outcome, and optional `common_causes`.
- Example: `python scripts/call_api.py --csv data.csv --treatment treatment --outcome outcome`
