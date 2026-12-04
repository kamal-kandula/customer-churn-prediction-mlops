"""Train and persist a reproducible churn classification baseline.

The model is intentionally trained from caller-supplied labeled records. It does
not ship a pretrained model or claim production performance on a public dataset.
"""
from __future__ import annotations

from pathlib import Path
import math
from typing import Any

NUMERIC_FEATURES = ["tenure_months", "monthly_charges", "support_tickets"]
CATEGORICAL_FEATURES = ["contract_type"]
TARGET = "churn"


def train_churn_model(records: list[dict[str, Any]], output_path: str | Path) -> dict[str, Any]:
    try:
        import joblib
        import pandas as pd
        from sklearn.compose import ColumnTransformer
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
        from sklearn.model_selection import train_test_split
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import OneHotEncoder, StandardScaler
    except ImportError as exc:
        raise RuntimeError("Model training requires: pip install -e '.[ml]'") from exc

    if not isinstance(records, list) or len(records) < 20:
        raise ValueError("at least 20 labeled customer records are required")
    required = set(NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET])
    for index, row in enumerate(records):
        if not isinstance(row, dict) or not required.issubset(row):
            raise ValueError(f"record[{index}] must include {sorted(required)}")
        if not isinstance(row[TARGET], (bool, int)) or row[TARGET] not in (0, 1, False, True):
            raise ValueError(f"record[{index}].churn must be boolean or 0/1")
    frame = pd.DataFrame(records)
    labels = frame[TARGET].astype(int)
    if labels.nunique() != 2 or labels.value_counts().min() < 4:
        raise ValueError("training requires at least four examples in each churn class")

    features = frame[NUMERIC_FEATURES + CATEGORICAL_FEATURES].copy()
    for column in NUMERIC_FEATURES:
        features[column] = pd.to_numeric(features[column], errors="coerce")
    if features[NUMERIC_FEATURES].isna().any().any():
        raise ValueError("numeric features must be present and numeric")
    if not all(math.isfinite(float(value)) for value in features[NUMERIC_FEATURES].to_numpy().ravel()):
        raise ValueError("numeric features must be finite")

    x_train, x_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.25, random_state=42, stratify=labels
    )
    preprocess = ColumnTransformer([
        ("numeric", StandardScaler(), NUMERIC_FEATURES),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ])
    pipeline = Pipeline([
        ("preprocess", preprocess),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
    ])
    pipeline.fit(x_train, y_train)
    predictions = pipeline.predict(x_test)
    probabilities = pipeline.predict_proba(x_test)[:, 1]
    metrics = {
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "precision": round(float(precision_score(y_test, predictions, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, predictions, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, predictions, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, probabilities)), 4),
    }
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, destination)
    from .tracking import log_training_run, upload_model_to_s3
    tracking_run_id = log_training_run(
        metrics, {"algorithm": "logistic_regression", "train_rows": len(x_train)}, str(destination)
    )
    s3_uri = upload_model_to_s3(str(destination))
    return {
        "model_path": str(destination),
        "algorithm": "standardized numeric + one-hot categorical logistic regression",
        "train_rows": len(x_train),
        "test_rows": len(x_test),
        "class_balance": {str(key): int(value) for key, value in labels.value_counts().sort_index().items()},
        "metrics": metrics,
        "mlflow_run_id": tracking_run_id,
        "s3_artifact_uri": s3_uri,
        "limitations": [
            "Metrics are a single stratified holdout estimate, not proof of production performance.",
            "Training data quality, representativeness, leakage, calibration, and threshold selection require review.",
            "Do not use the model as the sole basis for customer treatment or service eligibility.",
        ],
    }
