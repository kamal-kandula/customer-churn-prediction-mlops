from fastapi.testclient import TestClient
from customer_churn_prediction_mlops.api import app

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_analyze_endpoint_returns_domain_result():
    response = client.post("/analyze", json={"records": [{"customer_id":"c1","tenure_months":2,"monthly_charges":120,"support_tickets":3,"contract_type":"month_to_month"}]})
    assert response.status_code == 200
    assert "result" in response.json()
    assert response.json()["result"] is not None


def test_invalid_payload_returns_422():
    response = client.post("/analyze", json={"records": "not-a-list"})
    assert response.status_code == 422


def test_train_endpoint_persists_model_artifact(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    records = []
    for index in range(80):
        churn = index % 2 == 0
        records.append({
            "customer_id": f"customer-{index}",
            "tenure_months": 2 if churn else 30,
            "monthly_charges": 125 if churn else 65,
            "support_tickets": 4 if churn else 0,
            "contract_type": "month_to_month" if churn else "two_year",
            "churn": churn,
        })
    response = client.post("/train", json={
        "records": records,
        "output_path": "artifacts/model.joblib"
    })
    assert response.status_code == 200
    assert (tmp_path / "artifacts/model.joblib").exists()
    assert response.json()["metrics"]["roc_auc"] >= 0.0


def test_train_endpoint_rejects_unsafe_artifact_path():
    response = client.post("/train", json={
        "records": [],
        "output_path": "../outside.joblib"
    })
    assert response.status_code == 422


def test_train_endpoint_rejects_windows_style_traversal():
    response = client.post("/train", json={
        "records": [],
        "output_path": "..\\\\outside.joblib"
    })
    assert response.status_code == 422
    assert "safe relative path" in response.json()["detail"]
