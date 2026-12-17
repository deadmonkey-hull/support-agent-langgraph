import json
from pathlib import Path

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from agent.config import Settings
from agent.graph import HANDOFF_TEXT, _parse_check, build_graph, window
from agent.store import Store

DATA = Path(__file__).parent.parent / "data"
needs_data = pytest.mark.skipif(
    not (DATA / "orders.json").exists(), reason="run scripts/fetch_data.py first"
)


class Scripted(GenericFakeChatModel):
    """Fake chat model that replays a fixed list of messages and accepts bind_tools."""

    def bind_tools(self, tools, **kwargs):
        return self


def scripted(*messages):
    return Scripted(messages=iter(messages))


def call(name, args, id="c1"):
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": id}])


def check(ok=True, confidence=0.95):
    return AIMessage(json.dumps({"ok": ok, "confidence": confidence, "reason": "test"}))


# ---- pure helpers ----


def test_window_keeps_last_turns():
    msgs = [
        HumanMessage("1"),
        AIMessage("a"),
        HumanMessage("2"),
        AIMessage("b"),
        HumanMessage("3"),
        AIMessage("c"),
    ]
    assert [m.content for m in window(msgs, 2)] == ["2", "b", "3", "c"]
    assert window(msgs, 5) == msgs


def test_parse_check_handles_junk():
    assert _parse_check('sure! {"ok": true, "confidence": 0.9, "reason": "x"}')["ok"]
    bad = _parse_check("I think it is fine")
    assert bad["ok"] is False and bad["confidence"] == 0.0


# ---- graph paths ----


@pytest.fixture
def store():
    return Store.load(DATA).copy()


@pytest.fixture
def pending(store):
    order = next(o for o in store.orders.values() if o["status"] == "pending")
    return order, store.users[order["user_id"]]


def run(graph, text, thread="t"):
    cfg = {"configurable": {"thread_id": thread}}
    return graph.invoke({"messages": [HumanMessage(text)]}, cfg), cfg


@needs_data
def test_write_action_waits_for_operator(store, pending):
    order, user = pending
    llm = scripted(
        call("find_user_id_by_email", {"email": user["email"]}),
        call(
            "cancel_pending_order",
            {"order_id": order["order_id"], "reason": "no longer needed"},
            id="c2",
        ),
        AIMessage("Done, your order is cancelled."),
    )
    g = build_graph(store, Settings(), "policy", MemorySaver(), llm=llm, checker=scripted(check()))

    result, cfg = run(g, "cancel please, yes")
    assert "__interrupt__" in result
    assert result["__interrupt__"][0].value["action"] == "cancel_pending_order"
    assert store.orders[order["order_id"]]["status"] == "pending"  # nothing ran yet

    result = g.invoke(Command(resume="approve"), cfg)
    assert store.orders[order["order_id"]]["status"] == "cancelled"
    assert result["user_id"] == order["user_id"]


@needs_data
def test_operator_rejects(store, pending):
    order, _ = pending
    llm = scripted(
        call("cancel_pending_order", {"order_id": order["order_id"], "reason": "no longer needed"}),
        AIMessage("Sorry, I could not cancel it."),
    )
    g = build_graph(store, Settings(), "policy", MemorySaver(), llm=llm, checker=scripted(check()))
    _, cfg = run(g, "cancel")
    result = g.invoke(Command(resume="reject"), cfg)
    assert store.orders[order["order_id"]]["status"] == "pending"
    tool_msgs = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert "not approved" in tool_msgs[-1].content


@needs_data
def test_low_confidence_escalates(store, pending):
    order, _ = pending
    llm = scripted(
        call("cancel_pending_order", {"order_id": order["order_id"], "reason": "no longer needed"})
    )
    g = build_graph(
        store,
        Settings(),
        "policy",
        MemorySaver(),
        llm=llm,
        checker=scripted(check(ok=True, confidence=0.4)),
    )
    result, _ = run(g, "cancel")
    assert result["escalated"]
    assert result["messages"][-1].content == HANDOFF_TEXT
    assert store.orders[order["order_id"]]["status"] == "pending"


@needs_data
def test_retry_limit(store):
    bad = [call("get_order_details", {"order_id": f"#W000000{i}"}, id=f"c{i}") for i in range(5)]
    g = build_graph(
        store,
        Settings(max_tool_retries=2),
        "policy",
        MemorySaver(),
        llm=scripted(*bad),
        checker=scripted(),
    )
    result, _ = run(g, "where is my order")
    assert result["escalated"]
    assert result["escalation_reason"] == "too many failed attempts"
    assert sum(isinstance(m, ToolMessage) for m in result["messages"]) == 3
