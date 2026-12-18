from src.advisor.agent import run_agent


def main():
    print("FinGuard AI Advisor. Type 'exit' or 'quit' to stop.")
    while True:
        try:
            q = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in {"exit", "quit"}:
            break
        print("Advisor:", run_agent(q))


if __name__ == "__main__":
    main()