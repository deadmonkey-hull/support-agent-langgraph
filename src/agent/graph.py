"""The support agent graph.

agent ──(read tool)──────────────────────────────► tools ──► agent
  │ ──(write tool)──► self_check ──(ok)──► approval ──► tools
  │                        │ (low confidence)    │ (rejected)
  │                        ▼                     ▼
  │                    escalate              agent
  └──(text)──► END
"""

import json
import logging
import re

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from agent.config import Settings
from agent.llm import answered_by, build_llm
from agent.prompts import SELF_CHECK, SYSTEM
from agent.state import AgentState
from agent.store import Store
from agent.tools import WRITE_TOOLS, build_tools

log = logging.getLogger(__name__)

AUTH_TOOLS = {"find_user_id_by_email", "find_user_id_by_name_zip"}
HANDOFF_TEXT = (
    "I'm transferring you to a human colleague who can take it from here. "
    "They will see our full conversation, so you won't need to repeat anything."
)


def window(messages: list, turns: int) -> list:
    """Keep the last `turns` customer turns with everything that followed them.

    Older context is dropped on purpose: durable facts (who the customer is) live in
    state, not in the transcript, so a long chat doesn't blow up the prompt.
    """
    human_idx = [i for i, m in enumerate(messages) if isinstance(m, HumanMessage)]
    if len(human_idx) <= turns:
        return messages
    return messages[human_idx[-turns] :]


def _parse_check(text: str) -> dict:
    match = re.search(r"\{.*\}", text, re.S)
    try:
        data = json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        data = {}
    return {
        "ok": bool(data.get("ok", False)),
        "confidence": float(data.get("confidence", 0.0)),
        "reason": str(data.get("reason", "could not parse self-check")),
    }


def _text(message) -> str:
    content = message.content
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return content or ""


def build_graph(
    store: Store, cfg: Settings, policy: str, checkpointer=None, llm=None, checker=None
):
    """llm/checker can be injected (tests use scripted fake models)."""
    tools = {t.name: t for t in build_tools(store)}
    llm = llm or build_llm(cfg, list(tools.values()))
    checker = checker or build_llm(cfg)

    def agent(state: AgentState):
        session = (
            f"Authenticated customer: {state['user_id']}"
            if state.get("user_id")
            else "The customer is not authenticated yet."
        )
        system = SystemMessage(SYSTEM.format(session=session, policy=policy))
        history = window(state["messages"], cfg.memory_turns)
        reply = llm.invoke([system, *history])
        return {
            "messages": [reply],
            "models_used": [*state.get("models_used", []), answered_by(reply)],
        }

    def route_agent(state: AgentState):
        last = state["messages"][-1]
        calls = getattr(last, "tool_calls", None) or []
        if not calls:
            return END
        if any(c["name"] in WRITE_TOOLS for c in calls):
            return "self_check"
        return "tools"

    def self_check(state: AgentState):
        call = state["messages"][-1].tool_calls[0]
        convo = "\n".join(
            f"{type(m).__name__.replace('Message', '')}: {_text(m)[:500]}"
            for m in window(state["messages"][:-1], cfg.memory_turns)
            if _text(m)
        )
        prompt = SELF_CHECK.format(
            policy=policy,
            conversation=convo,
            action=call["name"],
            args=json.dumps(call["args"]),
        )
        result = _parse_check(_text(checker.invoke(prompt)))
        log.info("self-check %s: %s", call["name"], result)
        return {"last_check": result}

    def route_check(state: AgentState):
        check = state["last_check"]
        if check["confidence"] < cfg.escalate_below_confidence:
            return "escalate"
        return "approval" if check["ok"] else "reject"

    def reject(state: AgentState):
        """Self-check found a problem it is sure about: send it back to the agent."""
        last = state["messages"][-1]
        reason = state["last_check"]["reason"]
        msgs = [
            ToolMessage(
                f"Error: action not executed, review failed: {reason}", tool_call_id=c["id"]
            )
            for c in last.tool_calls
        ]
        return {"messages": msgs, "retries": state.get("retries", 0) + 1}

    def approval(state: AgentState):
        """Human in the loop: an operator approves every database change."""
        call = state["messages"][-1].tool_calls[0]
        decision = interrupt(
            {"action": call["name"], "args": call["args"], "check": state["last_check"]}
        )
        if decision == "approve":
            return {}
        last = state["messages"][-1]
        msgs = [
            ToolMessage("Error: the action was not approved by the operator.", tool_call_id=c["id"])
            for c in last.tool_calls
        ]
        return {"messages": msgs}

    def route_approval(state: AgentState):
        return "agent" if isinstance(state["messages"][-1], ToolMessage) else "tools"

    def run_tools(state: AgentState):
        last = state["messages"][-1]
        out, update = [], {}
        failed = False
        for call in last.tool_calls:
            tool = tools.get(call["name"])
            if tool is None:
                result = f"Error: unknown tool {call['name']}"
            else:
                try:
                    result = tool.invoke(call["args"])
                except Exception as e:  # bad arguments from the model end up here
                    result = f"Error: {e}"
            failed = failed or str(result).startswith("Error")
            if call["name"] in AUTH_TOOLS and not str(result).startswith("Error"):
                update["user_id"] = result
            out.append(ToolMessage(str(result), tool_call_id=call["id"], name=call["name"]))
        update["messages"] = out
        update["retries"] = state.get("retries", 0) + 1 if failed else 0
        return update

    def route_retries(state: AgentState):
        return "escalate" if state.get("retries", 0) > cfg.max_tool_retries else "agent"

    def escalate(state: AgentState):
        last = state["messages"][-1]
        msgs = []
        # a dangling tool call must get an answer or the next model call fails
        for c in getattr(last, "tool_calls", None) or []:
            msgs.append(
                ToolMessage("Error: not executed, handed over to a human.", tool_call_id=c["id"])
            )
        if state.get("retries", 0) > cfg.max_tool_retries:
            reason = "too many failed attempts"
        else:
            check = state.get("last_check") or {}
            reason = f"low confidence ({check.get('confidence')}): {check.get('reason')}"
        msgs.append(AIMessage(HANDOFF_TEXT))
        log.info("escalated: %s", reason)
        return {"messages": msgs, "escalated": True, "escalation_reason": reason}

    g = StateGraph(AgentState)
    g.add_node("agent", agent)
    g.add_node("self_check", self_check)
    g.add_node("reject", reject)
    g.add_node("approval", approval)
    g.add_node("tools", run_tools)
    g.add_node("escalate", escalate)

    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", route_agent, ["tools", "self_check", END])
    g.add_conditional_edges("self_check", route_check, ["approval", "reject", "escalate"])
    g.add_conditional_edges("reject", route_retries, ["agent", "escalate"])
    g.add_conditional_edges("approval", route_approval, ["agent", "tools"])
    g.add_conditional_edges("tools", route_retries, ["agent", "escalate"])
    g.add_edge("escalate", END)
    return g.compile(checkpointer=checkpointer)
