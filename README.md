# ML Drift Monitor

Lightweight input-data drift monitoring for tabular machine learning projects.

The project compares a reference dataset used during training with a new production sample. It calculates the **Population Stability Index (PSI)** for numeric and categorical features, accounts for missing values, and produces a JSON report with `stable`, `warning`, and `alert` statuses.

> Current scope: input-data drift. The tool does not measure model quality when ground-truth labels are unavailable.

## Why this project

A model can receive valid API requests while its input distribution gradually changes. Without monitoring, this problem may remain invisible until business metrics degrade. ML Drift Monitor provides a small, testable baseline that can later be connected to an ML service, scheduler, or metrics system.

## Current functionality

- Numeric PSI based on reference-sample quantile bins.
- Categorical PSI over the union of observed categories.
- Missing-value drift as a separate bin/category.
- Configurable numeric bin count and PSI thresholds.
- Per-feature and overall statuses.
- JSON and self-contained HTML output through a CLI.
- Reproducible YAML configuration with CLI overrides.
- FastAPI health check and on-demand JSON drift reports.
- Dockerfile with a container health check.
- Automated tests for calculations, configuration, rendering, and API endpoints.

## Quickstart

Requires Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,api]"
pytest
ruff check .
```

Generate reproducible example data:

```bash
python examples/generate_data.py
```

Run the monitor:

```bash
ml-drift-monitor \
  --reference examples/reference.csv \
  --current examples/current.csv \
  --numeric amount \
  --categorical segment \
  --output drift_report.json \
  --html-output drift_report.html
```

Or use the included YAML configuration. Relative paths are resolved from the config file location:

```bash
ml-drift-monitor --config monitoring.example.yaml
```

Any CLI argument supplied alongside `--config` overrides the corresponding YAML value.

Example report structure:

```json
{
  "summary": {
    "reference_rows": 2000,
    "current_rows": 2000,
    "overall_status": "alert",
    "warnings": 0,
    "alerts": 2
  },
  "features": {
    "amount": {
      "type": "numeric",
      "psi": 0.51,
      "status": "alert",
      "reference_missing_share": 0.0,
      "current_missing_share": 0.05
    }
  }
}
```

The PSI values above illustrate the output format; run the example to reproduce actual values.

## Python API

```python
import pandas as pd
from ml_drift_monitor import compare_datasets

reference = pd.read_csv("reference.csv")
current = pd.read_csv("current.csv")

report = compare_datasets(
    reference=reference,
    current=current,
    numeric_features=["amount"],
    categorical_features=["segment"],
)
```

## FastAPI service

Install the API dependencies and start the service:

```bash
pip install -e ".[api]"
uvicorn ml_drift_monitor.api:app --reload
```

Endpoints:

- `GET /health` — service status and package version;
- `POST /drift/report` — drift report for JSON records;
- `GET /docs` — interactive OpenAPI documentation.

Example request:

```bash
curl -X POST http://127.0.0.1:8000/drift/report \
  -H "Content-Type: application/json" \
  -d '{
    "reference": [{"amount": 100.0}, {"amount": 110.0}],
    "current": [{"amount": 130.0}, {"amount": 150.0}],
    "numeric_features": ["amount"]
  }'
```

Each sample is limited to 50,000 records per request. This endpoint is an integration example, not an authentication-ready public gateway.

## Docker

```bash
docker build -t ml-drift-monitor .
docker run --rm -p 8000:8000 ml-drift-monitor
```

Then open `http://127.0.0.1:8000/docs` or call `GET /health`.

## Interpreting PSI

Default thresholds are common heuristics, not universal statistical rules:

- `PSI < 0.10` — `stable`;
- `0.10 <= PSI < 0.25` — `warning`;
- `PSI >= 0.25` — `alert`.

Thresholds should be calibrated using feature semantics, sample sizes, historical variability, and business impact. High-cardinality identifiers should not be monitored as ordinary categorical features.

## Roadmap

- [x] Numeric and categorical PSI.
- [x] Missing-value monitoring.
- [x] JSON CLI report.
- [x] Unit tests.
- [x] Self-contained HTML summary report.
- [ ] Distribution plots in the HTML report.
- [x] FastAPI endpoint for ML-service integration.
- [x] YAML configuration and custom alert thresholds.
- [ ] Prometheus metrics.
- [x] Dockerfile with a health check.
- [ ] Scheduled monitoring example.
- [ ] Model-performance monitoring when delayed labels arrive.

## Tech stack

Python, pandas, NumPy, PyYAML, FastAPI, Pydantic, Uvicorn, Docker, pytest, Ruff.

## License

MIT
