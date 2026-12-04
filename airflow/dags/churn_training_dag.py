"""Airflow DAG for scheduled, reproducible churn model training.

Configure CHURN_TRAINING_DATA_PATH and CHURN_MODEL_PATH in the Airflow worker
environment. The input file is JSON Lines containing labeled customer records.
"""
from __future__ import annotations

import json
import os
from datetime import datetime

from airflow import DAG
from airflow.operators.python import PythonOperator


def train_and_track():
    from customer_churn_prediction_mlops.model import train_churn_model
    from customer_churn_prediction_mlops.tracking import log_training_run, upload_model_to_s3

    input_path = os.environ["CHURN_TRAINING_DATA_PATH"]
    output_path = os.environ.get("CHURN_MODEL_PATH", "artifacts/churn_model.joblib")
    with open(input_path, encoding="utf-8") as source:
        records = [json.loads(line) for line in source if line.strip()]
    result = train_churn_model(records, output_path)
    run_id = log_training_run(
        result["metrics"],
        {"algorithm": result["algorithm"], "train_rows": result["train_rows"]},
        result["model_path"],
    )
    s3_uri = upload_model_to_s3(result["model_path"])
    return {"metrics": result["metrics"], "mlflow_run_id": run_id, "s3_uri": s3_uri}


with DAG(
    dag_id="customer_churn_training",
    start_date=datetime(2025, 1, 1),
    schedule=None,
    catchup=False,
    tags=["mlops", "churn"],
) as dag:
    train = PythonOperator(task_id="train_validate_track_model", python_callable=train_and_track)
