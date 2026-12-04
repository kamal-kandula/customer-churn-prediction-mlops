import pytest

from customer_churn_prediction_mlops.model import train_churn_model


def make_records():
    rows = []
    for index in range(80):
        churn = index % 2 == 0
        rows.append({
            "customer_id": f"customer-{index}",
            "tenure_months": 2 if churn else 30,
            "monthly_charges": 125 if churn else 65,
            "support_tickets": 4 if churn else 0,
            "contract_type": "month_to_month" if churn else "two_year",
            "churn": churn,
        })
    return rows


def test_train_pipeline_persists_model_and_reports_holdout_metrics(tmp_path):
    pytest.importorskip("sklearn")
    output = tmp_path / "model.joblib"
    result = train_churn_model(make_records(), output)
    assert output.exists()
    assert result["train_rows"] + result["test_rows"] == 80
    assert set(result["metrics"]) == {"accuracy", "precision", "recall", "f1", "roc_auc"}
    assert all(0 <= value <= 1 for value in result["metrics"].values())


def test_training_rejects_non_finite_numeric_features(tmp_path):
    rows = make_records()
    rows[0]["monthly_charges"] = float("inf")
    with pytest.raises(ValueError, match="finite"):
        train_churn_model(rows, tmp_path / "bad.joblib")
