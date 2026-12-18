"""Tracing.

Every graph step is written as one JSON line to runs/traces/<thread>.jsonl: node name,
latency, tool calls and their results, self-check verdicts and which model answered.
If LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY are set and the langfuse package is
installed, the same run is also sent to Langfuse as a LangChain callback.
"""

import json
import logging
import os
import time
from collections.abc import Callable
from pathlib import Path

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.types import Command

from agent.llm import answered_by

log = logging.getLogger(__name__)


def langfuse_callbacks() -> list:
    if not (os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")):
        return []
    try:
        from langfuse.langchain import CallbackHandler
    except ImportError:
        log.warning("langfuse keys set but the package is not installed, skipping")
        return []
    return [CallbackHandler()]


def _summarise(node: str, update: dict) -> dict:
    event: dict = {"node": node}
    for m in (update or {}).get("messages", []):
        if isinstance(m, AIMessage):
            event["model"] = answered_by(m)
            if m.tool_calls:
                event["tool_calls"] = [{"name": c["name"], "args": c["args"]} for c in m.tool_calls]
            usage = getattr(m, "usage_metadata", None)
            if usage:
                event["tokens"] = usage.get("total_tokens")
        elif isinstance(m, ToolMessage):
            event.setdefault("tool_results", []).append(str(m.content)[:300])
    for key in ("last_check", "escalated", "escalation_reason", "user_id"):
        if update and update.get(key) is not None:
            event[key] = update[key]
    return event


class Tracer:
    def __init__(self, thread_id: str, out_dir: Path = Path("runs/traces")):
        out_dir.mkdir(parents=True, exist_ok=True)
        self.path = out_dir / f"{thread_id}.jsonl"
        self.thread_id = thread_id
        self.events: list[dict] = []

    def write(self, event: dict) -> None:
        event = {"ts": round(time.time(), 3), "thread": self.thread_id, **event}
        self.events.append(event)
        with open(self.path, "a") as f:
            f.write(json.dumps(event, default=str) + "\n")

    def run_turn(self, graph, payload, config: dict, on_interrupt: Callable[[dict], str]) -> dict:
        """Run one customer turn to completion, resolving approval interrupts on the way."""
        config = {**config, "callbacks": langfuse_callbacks()}
        while True:
            interrupted = None
            t = time.perf_counter()
            for chunk in graph.stream(payload, config, stream_mode="updates"):
                for node, update in chunk.items():
                    if node == "__interrupt__":
                        interrupted = update[0].value
                        continue
                    event = _summarise(node, update)
                    event["ms"] = round((time.perf_counter() - t) * 1000)
                    self.write(event)
                    t = time.perf_counter()
            if interrupted is None:
                return graph.get_state(config).values
            decision = on_interrupt(interrupted)
            self.write({"node": "operator", "action": interrupted["action"], "decision": decision})
            payload = Command(resume=decision)
