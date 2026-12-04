from __future__ import annotations
from typing import Any

def validate_records(records: list[dict[str,Any]]) -> list[str]:
    if not isinstance(records,list): return ["records must be a list"]
    errors=[]
    for i,r in enumerate(records):
        if not isinstance(r,dict): errors.append(f"record[{i}] must be an object"); continue
        for f in ("customer_id","tenure_months","monthly_charges","support_tickets"):
            if f not in r: errors.append(f"record[{i}].{f} is required")
    return errors

def analyze(records: list[dict[str,Any]]) -> list[dict[str,Any]]:
    out=[]
    for r in records:
        tenure=max(0,float(r.get("tenure_months",0))); charges=max(0,float(r.get("monthly_charges",0))); tickets=max(0,int(r.get("support_tickets",0)))
        score=0.0; reasons=[]
        if tenure<6: score+=.30; reasons.append("short_tenure")
        elif tenure<12: score+=.15; reasons.append("early_tenure")
        if charges>=100: score+=.25; reasons.append("high_monthly_charges")
        if tickets>=3: score+=min(.35,.10*tickets); reasons.append("support_contact_frequency")
        if r.get("contract_type")=="month_to_month": score+=.20; reasons.append("month_to_month_contract")
        out.append({"customer_id":r.get("customer_id"),"risk_score":round(min(score,1),4),"risk_band":"high" if score>=.6 else "medium" if score>=.3 else "low","reason_codes":reasons})
    return out

