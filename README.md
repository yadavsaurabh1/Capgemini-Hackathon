# CSV Insight Agent

An AI-powered data analysis agent that analyzes CSV files, detects trends and anomalies, generates visualizations, and narrates business insights with the Cursor SDK (or OpenAI as fallback).

## Features

- **Deterministic analytics** — pandas/numpy profiling, Z-score anomaly detection, trend & correlation analysis
- **LLM narration** — Cursor SDK or OpenAI narrates insights from verified computed facts (no hallucinated numbers)
- **Visualizations** — Plotly charts (distributions, trends, outliers, scatter/correlation)
- **Reproducibility** — Same CSV produces identical statistical results
- **Evaluation** — Golden dataset with automated pytest checks

## Quick start

```bash
# 1. Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure API key (copy .env.example if needed)
cp .env.example .env
# Edit .env and set CURSOR_API_KEY from https://cursor.com/dashboard/integrations

# 4. Run tests (no LLM required)
pytest eval/tests/ -v

# 5. Start API
uvicorn app.api.main:app --reload

# 6. Start UI (new terminal)
streamlit run ui/app.py
```

Open http://localhost:8501, upload a CSV, and click **Analyze**.

## API

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check |
| `/analyze` | POST | Upload CSV (`file`), optional `use_llm=true` |

Example:

```bash
curl -X POST "http://127.0.0.1:8000/analyze" \
  -F "file=@eval/golden/sales_sample.csv"
```

## Project structure

```
app/
  analytics/   # Profiling, anomalies, trends, correlations
  agent/       # LLM narration prompts
  api/         # FastAPI backend
  models/      # Pydantic schemas
  services/    # Analysis orchestration
  viz/         # Plotly chart builders
ui/            # Streamlit frontend
eval/golden/   # Sample CSV + expected results
eval/tests/    # Automated validation tests
```

## Evaluation criteria mapping

| Criterion | Implementation |
|-----------|----------------|
| Insight correctness | Stats computed in code; LLM only narrates provided facts |
| Anomaly detection | Z-score outlier detection (threshold ≥ 3σ) |
| Narration clarity | Structured prompts with headline + narrative + recommendation |
| Visualization usefulness | Charts tied to specific insights (trends, outliers, correlations) |
| Reproducibility | Deterministic pipeline + golden dataset tests |
