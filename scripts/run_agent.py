import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from agentic import PlanningAgent  # noqa: E402
from agentic.streaming import stream_text  # noqa: E402


def main() -> None:
    agent = PlanningAgent()
    print("agentic-tool-router — type a query, or 'quit' to exit")
    print("try: 'what is 12 * 4 then convert 10 km to miles then what is graphrag'\n")

    while True:
        query = input("> ").strip()
        if query.lower() in {"quit", "exit"}:
            break
        if not query:
            continue

        response = agent.run(query)
        for step in response.steps:
            tool_label = step.tool_used or "none"
            for chunk in stream_text(f"[{tool_label} @ {step.confidence:.2f}] {step.result}"):
                print(chunk, end="", flush=True)
                time.sleep(0.01)
            print()


if __name__ == "__main__":
    main()
