"""Rule-based churn risk scoring with explicit, explainable feature contributions."""
from __future__ import annotations

import math
from typing import Any


def validate_records(records: Any) -> list[str]:
    if not isinstance(records, list):
        return ["records must be a list"]
    errors: list[str] = []
    seen: set[str] = set()
    for index, row in enumerate(records):
        if not isinstance(row, dict):
            errors.append(f"record[{index}] must be an object")
            continue
        customer_id = row.get("customer_id")
        if not isinstance(customer_id, str) or not customer_id.strip():
            errors.append(f"record[{index}].customer_id must be non-empty text")
        elif customer_id in seen:
            errors.append(f"record[{index}].customer_id is duplicated")
        else:
            seen.add(customer_id)
        for field in ("tenure_months", "monthly_charges", "support_tickets"):
            try:
                value = float(row.get(field, 0))
            except (TypeError, ValueError):
                errors.append(f"record[{index}].{field} must be numeric")
                continue
            if not math.isfinite(value) or value < 0:
                errors.append(f"record[{index}].{field} must be finite and non-negative")
            if field in {"tenure_months", "support_tickets"} and value != int(value):
                errors.append(f"record[{index}].{field} must be a whole number")
        if "contract_type" in row and row["contract_type"] not in {
            "month_to_month", "one_year", "two_year"
        }:
            errors.append(f"record[{index}].contract_type is unsupported")
    return errors


def analyze(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    errors = validate_records(records)
    if errors:
        raise ValueError("; ".join(errors))

    results = []
    for row in records:
        tenure = float(row.get("tenure_months", 0))
        charges = float(row.get("monthly_charges", 0))
        tickets = int(row.get("support_tickets", 0))
        score = 0.0
        reasons: list[str] = []

        if tenure < 6:
            score += 0.30
            reasons.append("short_tenure")
        elif tenure < 12:
            score += 0.15
            reasons.append("early_tenure")
        if charges >= 100:
            score += 0.25
            reasons.append("high_monthly_charges")
        if tickets >= 3:
            score += min(0.35, 0.10 * tickets)
            reasons.append("support_contact_frequency")
        if row.get("contract_type") == "month_to_month":
            score += 0.20
            reasons.append("month_to_month_contract")

        score = min(score, 1.0)
        results.append({
            "customer_id": row["customer_id"],
            "risk_score": round(score, 4),
            "risk_band": "high" if score >= 0.6 else "medium" if score >= 0.3 else "low",
            "reason_codes": reasons,
        })
    return results
