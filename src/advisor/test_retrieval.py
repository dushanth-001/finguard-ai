import os
from src.advisor.rag import get_vectorstore

CASES = {
    "Credit card utilization": "credit_utilization_policy",
    "Payments 90+ days late": "late_payment_policy",
    "Debt-to-income ratio": "debt_and_income_policy",
    "When can I reapply after rejection": "reapplication_policy",
}

store = get_vectorstore()
ok = 0
for query, expected in CASES.items():
    docs = store.similarity_search(query, k=2)
    files = [os.path.basename(d.metadata["source"]) for d in docs]
    hit = any(expected in f for f in files)
    ok += hit
    print("PASS" if hit else "FAIL", "|", query, "->", files)

print(f"\n{ok}/{len(CASES)} queries retrieved the right policy")