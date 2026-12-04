# Customer Churn Prediction & MLOps Platform

> Independent portfolio project · ML / MLOps

A churn-risk baseline that turns customer tenure, charges, support activity, and contract type into inspectable risk bands.

## What is implemented

`src/customer_churn_prediction_mlops/core.py` contains the domain logic. The public functions are `validate_records` and `analyze`; their inputs are ordinary Python records so the logic can be tested without cloud credentials.

The repository provides deterministic feature-based scoring. A fitted model, training dataset, calibration study, and model registry integration are separate steps.

## Technology

Python Scikit-learn XGBoost MLflow Airflow AWS Docker

## Run locally

Python 3.10 or newer is required. From this directory:

```bash
python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
python -m pytest -q
```

If you want to run the HTTP service, start it with the module shown in `pyproject.toml` and the package API file. The interactive API schema is available at `/docs` when the service is running.

## Repository layout

- `src/` — application and domain code
- `tests/` — deterministic tests using local inputs
- `data/` or `examples/` — small example inputs where included
- `docs/` — design, operations, and security notes
- `.github/workflows/` — automated checks

## Design notes

The domain logic is kept separate from cloud services and external providers. That makes the rules testable locally and leaves credentials, deployment topology, and managed-service choices in the infrastructure layer. Example records are synthetic. No production deployment, customer data, benchmark result, or cloud execution is claimed here.

## Next engineering steps

The next step is to connect the relevant managed service, add an integration test against that service, and record the runtime configuration used. Those steps should be completed before describing the project as deployed.

## License

MIT
