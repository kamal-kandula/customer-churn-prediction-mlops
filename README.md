# Customer Churn Prediction & Model Training Pipeline

A reproducible customer-churn baseline with two complementary paths: an explainable rules-based risk score and an optional supervised scikit-learn classifier trained from labeled customer records.

## Implemented

- Validate customer identifiers and numeric/categorical feature values.
- Produce deterministic risk scores with feature-level reason codes.
- Train a logistic-regression classifier using standardized numeric features and one-hot encoded contract type.
- Use a stratified, fixed-seed holdout split and report accuracy, precision, recall, F1, and ROC-AUC.
- Persist the fitted preprocessing + model pipeline as a Joblib artifact.
- Expose health, rules-based scoring, and model training through FastAPI.
- Run offline tests in GitHub Actions, including a model-artifact persistence test.

The rules-based score is a transparent heuristic, not a learned probability. The classifier is a baseline whose holdout metrics depend on the supplied dataset. This repository does not claim a model registry, deployed endpoint, MLflow tracking server, Airflow orchestration, or cloud execution.

## Setup

Requires Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
python -m pip install -e ".[dev,ml]"
pytest -q
```

## Run the API

```bash
uvicorn customer_churn_prediction_mlops.api:app --reload
```

Open http://127.0.0.1:8000/docs.

### Rules-based risk scoring

POST /analyze

```json
{
  "records": [
    {"customer_id": "C-1001", "tenure_months": 3, "monthly_charges": 115.0, "support_tickets": 4, "contract_type": "month_to_month"}
  ]
}
```

### Train a supervised model

POST /train

Supply at least 20 labeled records with both churn classes represented. Each record must include tenure_months, monthly_charges, support_tickets, contract_type, and boolean or 0/1 churn.

```json
{
  "records": [
    {"customer_id": "C-1001", "tenure_months": 3, "monthly_charges": 115.0, "support_tickets": 4, "contract_type": "month_to_month", "churn": true},
    {"customer_id": "C-1002", "tenure_months": 30, "monthly_charges": 65.0, "support_tickets": 0, "contract_type": "two_year", "churn": false}
  ],
  "output_path": "artifacts/churn_model.joblib"
}
```

The example illustrates the schema only; it is not a sufficient training dataset. Use a properly licensed, representative labeled dataset for meaningful model evaluation. The API response reports actual train/test row counts, class balance, holdout metrics, artifact path, and evaluation caveats.

## Project layout

- core.py: schema validation and explainable rules-based scoring.
- model.py: supervised preprocessing, train/test split, logistic regression, metrics, and artifact persistence.
- api.py: FastAPI endpoints.
- tests/: deterministic domain, API, and model-training tests.

## Model-use limitations

A single random holdout is not a production validation strategy. Before real use, add temporal validation, leakage checks, calibration, threshold selection tied to business costs, subgroup performance analysis, drift monitoring, and documented consent/retention controls. Do not use churn predictions as the sole basis for customer pricing, eligibility, or service decisions.

## License

MIT