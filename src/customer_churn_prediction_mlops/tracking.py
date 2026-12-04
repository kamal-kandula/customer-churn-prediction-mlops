"""Optional MLflow experiment tracking for churn training."""
from __future__ import annotations

import os
from typing import Any


def log_training_run(metrics: dict[str, float], params: dict[str, Any], artifact_path: str) -> str | None:
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI")
    if not tracking_uri:
        return None
    try:
        import mlflow
    except ImportError as exc:
        raise RuntimeError("MLflow tracking requires pip install -e '.[mlops]'") from exc
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(os.environ.get("MLFLOW_EXPERIMENT_NAME", "customer-churn"))
    with mlflow.start_run() as run:
        mlflow.log_params({key: str(value) for key, value in params.items()})
        mlflow.log_metrics({key: float(value) for key, value in metrics.items()})
        mlflow.log_artifact(artifact_path, artifact_path="model")
        return run.info.run_id


def upload_model_to_s3(artifact_path: str, bucket: str | None = None, key: str | None = None) -> str | None:
    bucket = bucket or os.environ.get("CHURN_MODEL_S3_BUCKET")
    if not bucket:
        return None
    try:
        import boto3
    except ImportError as exc:
        raise RuntimeError("S3 artifact upload requires pip install -e '.[aws]'") from exc
    from pathlib import Path
    path = Path(artifact_path)
    object_key = key or f"churn-models/{path.name}"
    boto3.client("s3").upload_file(str(path), bucket, object_key)
    return f"s3://{bucket}/{object_key}"
