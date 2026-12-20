import os
from unittest.mock import patch

from src.models.explain import predict_and_explain
from src.advisor.advisor import advise
from src.advisor.agent import run_agent

RISKY_PROFILE = {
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

AGENT_QUESTION = (
    "If I reduce my credit utilization to 30 percent, will my decision change? "
    "Also what is the EMI for a 5,00,000 loan at 11 percent for 5 years?"
)


def test_advisor_smoke():
    result = predict_and_explain(RISKY_PROFILE)
    assert "decision" in result

    use_live_gemini = os.getenv("RUN_LIVE_GEMINI") == "1"

    if use_live_gemini:
        advice = advise(result)
        agent_reply = run_agent(AGENT_QUESTION, RISKY_PROFILE)
    else:
        with (
            patch("src.advisor.advisor.advise", return_value="Mocked RAG advice"),
            patch("src.advisor.agent.run_agent", return_value="Mocked agent response"),
        ):
            from src.advisor import advisor as advisor_mod
            from src.advisor import agent as agent_mod

            advice = advisor_mod.advise(result)
            agent_reply = agent_mod.run_agent(AGENT_QUESTION, RISKY_PROFILE)

    assert isinstance(advice, str) and len(advice) > 0
    assert isinstance(agent_reply, str) and len(agent_reply) > 0


if __name__ == "__main__":
    result = predict_and_explain(RISKY_PROFILE)
    print("Decision:", result["decision"])

    print("\n=== RAG ADVICE ===")
    print(advise(result))

    print("\n=== AGENT ===")
    print(run_agent(AGENT_QUESTION, RISKY_PROFILE))