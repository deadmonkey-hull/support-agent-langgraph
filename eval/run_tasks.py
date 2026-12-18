"""Run the agent on tau-bench retail tasks with an LLM playing the customer.

A task passes when the database after the conversation is exactly the database you
get by applying the task's reference actions (same check tau-bench uses), and every
required piece of information was given to the customer. The operator approval step is
auto-approved here: the point is to measure the agent, not a human.

    python eval/run_tasks.py --n 20
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver

sys.path.insert(0, str(Path(__file__).parent))

from tasks import load_tasks  # noqa: E402

from agent.config import settings  # noqa: E402
from agent.graph import _text, build_graph  # noqa: E402
from agent.llm import build_llm  # noqa: E402
from agent.store import Store  # noqa: E402
from agent.tracing import Tracer  # noqa: E402

log = logging.getLogger("eval")

USER_SIM = """You are a customer talking to an online store's support agent.
Your situation and goal:

{instruction}

Rules: write only the customer's next message, short and natural. Reveal details only
when asked or when needed. Don't invent information that is not in your situation.
When your goal is done, or it clearly can't be done, reply with exactly ###STOP###."""

MAX_TURNS = 12


def gold_hash(base: Store, task: dict) -> str:
    s = base.copy()
    for a in task["actions"]:
        if hasattr(s, a["name"]):
            getattr(s, a["name"])(**a["kwargs"])
    return s.state_hash()


def simulate(task: dict, base: Store, policy: str, user_llm, idx: int) -> dict:
    store = base.copy()
    graph = build_graph(store, settings, policy, checkpointer=MemorySaver())
    thread = f"task{idx:03d}"
    tracer = Tracer(thread, Path("runs/eval_traces"))
    cfg = {"configurable": {"thread_id": thread}}
    sim = [SystemMessage(USER_SIM.format(instruction=task["instruction"]))]
    sim.append(HumanMessage("Hi! How can I help you today?"))
    state: dict = {}
    agent_text = []
    turns = 0
    t0 = time.perf_counter()
    while turns < MAX_TURNS:
        turns += 1
        try:
            user_msg = _text(user_llm.invoke(sim)).strip()
        except Exception as e:
            log.warning("user simulator failed: %s", e)
            return {"task": idx, "infra_error": f"user simulator: {type(e).__name__}"}
        if "###STOP###" in user_msg:
            break
        sim.append(AIMessage(user_msg))
        state = tracer.run_turn(
            graph, {"messages": [HumanMessage(user_msg)]}, cfg, lambda _: "approve"
        )
        reply = _text(state["messages"][-1])
        agent_text.append(reply)
        sim.append(HumanMessage(reply))
        if state.get("escalated"):
            break

    said = " ".join(agent_text).replace(",", "")
    outputs_ok = all(o.replace(",", "") in said for o in task.get("outputs", []))
    db_ok = store.state_hash() == gold_hash(base, task)
    models = state.get("models_used", [])
    reason = state.get("escalation_reason") or ""
    if reason.startswith("llm unavailable"):
        # provider outage, not an agent decision: rerun later, don't score it
        return {"task": idx, "infra_error": reason}
    return {
        "task": idx,
        "success": db_ok and outputs_ok,
        "db_ok": db_ok,
        "outputs_ok": outputs_ok,
        "escalated": bool(state.get("escalated")),
        "escalation_reason": state.get("escalation_reason"),
        "turns": turns,
        "agent_steps": len(models),
        "fallback_used": any("gemini" not in m for m in models),
        "seconds": round(time.perf_counter() - t0, 1),
    }


def summarise(rows: list[dict]) -> dict:
    skipped = sum("infra_error" in r for r in rows)
    rows = [r for r in rows if "infra_error" not in r]
    n = len(rows) or 1
    return {
        "tasks": len(rows),
        "skipped_infra_errors": skipped,
        "action_accuracy": round(sum(r["success"] for r in rows) / n, 3),
        "deflection_rate": round(sum(not r["escalated"] for r in rows) / n, 3),
        "escalation_rate": round(sum(r["escalated"] for r in rows) / n, 3),
        "avg_agent_steps": round(sum(r["agent_steps"] for r in rows) / n, 1),
        "fallback_used": sum(r["fallback_used"] for r in rows),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=20, help="first N test tasks")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--out", default="eval/results.jsonl")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    base = Store.load(settings.data_dir)
    policy = (settings.data_dir / "policy.md").read_text()
    tasks = load_tasks(settings.data_dir / "tasks_test.py")
    user_llm = build_llm(settings)

    out = Path(args.out)
    done = {}
    if out.exists():
        rows = map(json.loads, out.read_text().splitlines())
        done = {r["task"]: r for r in rows if "infra_error" not in r}  # retry those
    with open(out, "a") as f:
        for idx in range(args.start, min(args.start + args.n, len(tasks))):
            if idx in done:
                continue
            row = simulate(tasks[idx], base, policy, user_llm, idx)
            log.info("task %d: %s", idx, row)
            if "infra_error" in row:
                time.sleep(60)  # free tier is 15 requests/min per model, let it recover
            done[idx] = row
            f.write(json.dumps(row) + "\n")
            f.flush()

    rows = [done[i] for i in sorted(done) if args.start <= i < args.start + args.n]
    summary = summarise(rows)
    print(json.dumps(summary, indent=2))
    Path("eval/summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
