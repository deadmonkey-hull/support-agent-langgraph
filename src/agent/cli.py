"""Chat with the agent in the terminal. You play the customer and the operator.

support-agent                  # new conversation
support-agent --thread abc     # continue a saved conversation
"""

import argparse
import logging
import uuid
from pathlib import Path

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from agent.config import settings
from agent.graph import _text, build_graph
from agent.store import Store


def ask_operator(payload: dict) -> str:
    check = payload.get("check") or {}
    print("\n--- operator approval needed ---")
    print(f"action: {payload['action']}")
    for k, v in payload["args"].items():
        print(f"  {k}: {v}")
    print(
        f"self-check: ok={check.get('ok')} confidence={check.get('confidence')} "
        f"({check.get('reason')})"
    )
    answer = input("approve? [y/N] ").strip().lower()
    print("--------------------------------\n")
    return "approve" if answer in ("y", "yes") else "reject"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--thread", default=None, help="conversation id to resume")
    p.add_argument("--db", default="runs/checkpoints.sqlite")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)
    store = Store.load(settings.data_dir)
    policy = (settings.data_dir / "policy.md").read_text()
    thread = args.thread or uuid.uuid4().hex[:8]
    Path(args.db).parent.mkdir(parents=True, exist_ok=True)

    with SqliteSaver.from_conn_string(args.db) as saver:
        graph = build_graph(store, settings, policy, checkpointer=saver)
        cfg = {"configurable": {"thread_id": thread}}
        print(f"conversation {thread}. ctrl+c to quit.\n")
        while True:
            try:
                text = input("you> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not text:
                continue
            result = graph.invoke({"messages": [HumanMessage(text)]}, cfg)
            while "__interrupt__" in result:
                decision = ask_operator(result["__interrupt__"][0].value)
                result = graph.invoke(Command(resume=decision), cfg)
            print(f"agent> {_text(result['messages'][-1])}\n")
            if result.get("escalated"):
                print(f"[escalated to a human: {result.get('escalation_reason')}]")
                break


if __name__ == "__main__":
    main()
