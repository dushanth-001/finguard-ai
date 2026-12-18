from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from src.advisor.rag import get_vectorstore, get_llm

PROMPT = ChatPromptTemplate.from_template("""
You are a helpful, professional bank loan advisor.
A loan application was {decision} (default probability: {prob}).

Main factors from the risk model:
{reasons}

Bank policy excerpts:
{context}

Rules:
- Use ONLY the policy excerpts above for policy facts. If something is not covered, say so.
- Give 3 to 4 clear, practical steps the customer can take, in simple English.
- Be polite and encouraging. Never promise that a future application will be approved.
""")


def advise(result: dict) -> str:
    store = get_vectorstore()

    # Only risk-increasing reasons matter for advice
    bad = [r for r in result["top_reasons"] if r["impact"] > 0][:3]

    seen, context_parts = set(), []
    for r in bad:
        for d in store.similarity_search(r["label"], k=2):
            if d.page_content not in seen:
                seen.add(d.page_content)
                context_parts.append(d.page_content)

    reasons_text = "\n".join(
        f"- {r['label']} = {r['value']} ({r['effect']})" for r in bad
    ) or "- No major risk factors"

    chain = PROMPT | get_llm() | StrOutputParser()
    return chain.invoke({
        "decision": result["decision"],
        "prob": result["default_probability"],
        "reasons": reasons_text,
        "context": "\n\n".join(context_parts),
    })