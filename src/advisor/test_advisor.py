from src.models.explain import predict_and_explain
from src.advisor.advisor import advise
from src.advisor.agent import run_agent

risky = {
    "revolving_utilization": 0.95,
    "age": 28,
    "past_due_30_59": 3,
    "debt_ratio": 0.8,
    "monthly_income": 2500,
    "open_credit_lines": 4,
    "past_due_90": 2,
    "real_estate_loans": 0,
    "past_due_60_89": 1,
    "dependents": 3,
}

result = predict_and_explain(risky)
print("Decision:", result["decision"])

print("\n=== RAG ADVICE ===")
print(advise(result))

print("\n=== AGENT ===")
q = (
    "If I reduce my credit utilization to 30 percent, will my decision change? "
    "Also what is the EMI for a 5,00,000 loan at 11 percent for 5 years?"
)
print(run_agent(q, risky))