from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from src.advisor.rag import get_vectorstore, get_llm, text_of
from src.models.explain import predict_and_explain


def make_tools(customer: dict):
    store = get_vectorstore()

    @tool
    def search_policy(query: str) -> str:
        """Search the bank's loan policy documents for rules and guidance."""
        docs = store.similarity_search(query, k=3)
        return "\n".join(d.page_content for d in docs)

    @tool
    def emi_calculator(principal: float, annual_rate_percent: float, years: float) -> str:
        """Calculate monthly EMI for a loan amount, yearly interest rate (percent) and tenure in years."""
        r = annual_rate_percent / 12 / 100
        n = int(years * 12)
        emi = principal / n if r == 0 else principal * r * (1 + r) ** n / ((1 + r) ** n - 1)
        return f"Monthly EMI = {emi:,.2f}"

    @tool
    def what_if(revolving_utilization: float = -1,
                debt_ratio: float = -1,
                monthly_income: float = -1) -> str:
        """Re-run the risk model after changing the customer's data.
        Use -1 for any value that should stay unchanged.
        revolving_utilization is 0 to 1.5 (0.3 means 30 percent)."""
        changed = dict(customer)
        if revolving_utilization >= 0:
            changed["revolving_utilization"] = revolving_utilization
        if debt_ratio >= 0:
            changed["debt_ratio"] = debt_ratio
        if monthly_income >= 0:
            changed["monthly_income"] = monthly_income
        res = predict_and_explain(changed)
        return f"Decision: {res['decision']}, default probability: {res['default_probability']}"

    return [search_policy, emi_calculator, what_if]


SYSTEM = (
    "You are FinGuard, a bank loan advisor agent. Use the tools when needed: "
    "what_if for 'what if I change X' questions, emi_calculator for EMI, "
    "search_policy for bank rules. Do not guess numbers; use tools. "
    "Never promise a future approval. Answer briefly and politely."
)


def run_agent(question: str, customer: dict, max_steps: int = 5) -> str:
    tools = make_tools(customer)
    tool_map = {t.name: t for t in tools}
    llm = get_llm().bind_tools(tools)

    messages = [SystemMessage(content=SYSTEM), HumanMessage(content=question)]
    for _ in range(max_steps):
        ai = llm.invoke(messages)
        messages.append(ai)
        if not ai.tool_calls:
            return text_of(ai.content)
        for call in ai.tool_calls:
            out = tool_map[call["name"]].invoke(call["args"])
            print(f"  [tool used] {call['name']} {call['args']}")
            messages.append(ToolMessage(content=str(out), tool_call_id=call["id"]))
    return "Sorry, I could not complete that request."