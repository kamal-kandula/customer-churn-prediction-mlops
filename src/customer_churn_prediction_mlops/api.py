from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Any
import os
from pathlib import PureWindowsPath
from . import core
from .model import train_churn_model
app=FastAPI(title="Customer Churn Prediction & MLOps Platform",version="1.0.0",description="Portfolio reference API")
class AnalyzeRequest(BaseModel):
    records: list[dict[str,Any]]
@app.get("/health")
def health(): return {"status":"ok","service":"customer_churn_prediction_mlops"}
@app.post("/analyze")
def analyze(payload: AnalyzeRequest):
    errors=core.validate_records(payload.records)
    if errors: raise HTTPException(status_code=422,detail=errors)
    try: return {"result":core.analyze(payload.records)}
    except (ValueError,KeyError,TypeError) as exc: raise HTTPException(status_code=400,detail=str(exc)) from exc


class TrainRequest(BaseModel):
    records: list[dict[str, Any]]
    output_path: str = "artifacts/churn_model.joblib"


@app.post("/train")
def train(payload: TrainRequest):
    if not payload.records:
        raise HTTPException(status_code=422, detail="records cannot be empty")
    if os.path.isabs(payload.output_path) or PureWindowsPath(payload.output_path).is_absolute() or ".." in payload.output_path.replace(chr(92), "/").split("/") :
        raise HTTPException(status_code=422, detail="output_path must be a safe relative path")
    try:
        return train_churn_model(payload.records, payload.output_path)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
