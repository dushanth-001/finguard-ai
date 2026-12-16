import json
import joblib
import pandas as pd
import shap
from src.models.features import FEATURES, add_features

model = joblib.load("artifacts/model.joblib")
with open("artifacts/meta.json") as f:
    THRESHOLD = json.load(f)["threshold"]

explainer = shap.TreeExplainer(model)

READABLE = {
    "revolving_utilization": "Credit card utilization",
    "age": "Age",
    "past_due_30_59": "Payments 30-59 days late",
    "debt_ratio": "Debt-to-income ratio",
    "monthly_income": "Monthly income",
    "open_credit_lines": "Open credit lines",
    "past_due_90": "Payments 90+ days late",
    "real_estate_loans": "Real estate loans",
    "past_due_60_89": "Payments 60-89 days late",
    "dependents": "Number of dependents",
    "total_past_due": "Total late payments",
    "income_per_person": "Income per family member",
    "has_past_due": "Has any late payment",
}


def predict_and_explain(customer: dict, top_n: int = 5) -> dict:
    df = add_features(pd.DataFrame([customer]))[FEATURES]
    proba = float(model.predict_proba(df)[0, 1])
    shap_vals = explainer.shap_values(df)[0]

    reasons = []
    for feat, val, sv in zip(FEATURES, df.iloc[0], shap_vals):
        reasons.append({
            "feature": feat,
            "label": READABLE[feat],
            "value": round(float(val), 3),
            "impact": round(float(sv), 3),
            "effect": "increases risk" if sv > 0 else "reduces risk",
        })
    reasons.sort(key=lambda r: abs(r["impact"]), reverse=True)

    return {
        "decision": "REJECTED" if proba >= THRESHOLD else "APPROVED",
        "default_probability": round(proba, 4),
        "threshold": round(THRESHOLD, 4),
        "top_reasons": reasons[:top_n],
    }