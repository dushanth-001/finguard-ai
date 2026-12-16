import json
from src.models.explain import predict_and_explain

risky = {
    "revolving_utilization": 0.95, "age": 28, "past_due_30_59": 3,
    "debt_ratio": 0.8, "monthly_income": 2500, "open_credit_lines": 4,
    "past_due_90": 2, "real_estate_loans": 0, "past_due_60_89": 1,
    "dependents": 3,
}
safe = {
    "revolving_utilization": 0.05, "age": 52, "past_due_30_59": 0,
    "debt_ratio": 0.2, "monthly_income": 9000, "open_credit_lines": 8,
    "past_due_90": 0, "real_estate_loans": 2, "past_due_60_89": 0,
    "dependents": 1,
}

for name, c in [("RISKY", risky), ("SAFE", safe)]:
    print(f"\n=== {name} ===")
    print(json.dumps(predict_and_explain(c), indent=2))