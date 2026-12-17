from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    user_id: str | None  # set once authentication succeeds, survives memory trimming
    retries: int  # failed tool calls / rejected self-checks in a row
    escalated: bool
    escalation_reason: str | None
    last_check: dict[str, Any] | None
    models_used: list[str]
