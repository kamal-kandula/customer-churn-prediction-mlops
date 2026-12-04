import pytest

from customer_churn_prediction_mlops import core


def test_high_risk_customer_has_explainable_reasons():
    result = core.analyze([{
        "customer_id": "c1", "tenure_months": 2, "monthly_charges": 140,
        "support_tickets": 4, "contract_type": "month_to_month",
    }])[0]
    assert result["risk_band"] == "high"
    assert result["risk_score"] == 1.0
    assert "short_tenure" in result["reason_codes"]


def test_low_risk_customer_is_low():
    result = core.analyze([{
        "customer_id": "c2", "tenure_months": 36, "monthly_charges": 40,
        "support_tickets": 0, "contract_type": "two_year",
    }])[0]
    assert result["risk_band"] == "low"
    assert result["risk_score"] == 0.0


@pytest.mark.parametrize("field,value", [
    ("tenure_months", -1), ("monthly_charges", float("nan")),
    ("support_tickets", "many"),
])
def test_invalid_features_are_rejected(field, value):
    row = {"customer_id": "c1", "tenure_months": 12, "monthly_charges": 50, "support_tickets": 0}
    row[field] = value
    assert core.validate_records([row])


def test_duplicate_customer_ids_are_rejected():
    row = {"customer_id": "c1"}
    assert any("duplicated" in error for error in core.validate_records([row, row]))


def test_analysis_rejects_bad_input():
    with pytest.raises(ValueError):
        core.analyze([{"customer_id": "c1", "tenure_months": -1}])


def test_empty_input():
    assert core.analyze([]) == []


def test_count_and_tenure_features_must_be_whole_numbers():
    row = {"customer_id": "c1", "tenure_months": 1.5, "monthly_charges": 50, "support_tickets": 2.5}
    errors = core.validate_records([row])
    assert any("tenure_months must be a whole number" in error for error in errors)
    assert any("support_tickets must be a whole number" in error for error in errors)
