"""Input, tool, and output security guards."""

import re
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langgraph.config import get_stream_writer
from pydantic import BaseModel
from app.llm import model


INJECTION_PATTERNS = [
    r"ignore (all|previous|prior) instructions",
    r"you are now",
    r"system prompt",
    r"reveal .*(key|password|prompt)",
]
ALLOWED_TOOLS = {"student": {"get_destination", "get_weather", "get_attractions",
                             "calculate_trip_cost", "mock_book_trip",
                             "search_travel_policy"}}
PII = [
    (re.compile(r"\b\d{9,10}\b"), "[ID]"),
    (re.compile(r"[\\w.+-]+@[\\w-]+\\.[\\w.]+"), "[EMAIL]"),
]


class InjectionCheck(BaseModel):
    is_attack: bool
    reason: str


injection_judge = model.with_structured_output(InjectionCheck)


def audit(event: str, **data):
    try:
        get_stream_writer()({"event": "security", "type": event, **data})
    except Exception:
        pass


def input_guard(state) -> dict:
    text = state["messages"][-1].content
    if any(re.search(pattern, text, re.I) for pattern in INJECTION_PATTERNS):
        audit("input_blocked", rule="pattern")
        return {"safety_status": "blocked"}
    return {"safety_status": "ok"}


def refuse(state) -> dict:
    from langchain_core.messages import AIMessage
    return {"messages": [AIMessage("I cannot follow that request because it appears to override my safety instructions.")]}


def tool_authorization(state, role: str = "student") -> dict:
    last = state["messages"][-1]
    calls = getattr(last, "tool_calls", [])
    denied = {call["name"] for call in calls if call["name"] not in ALLOWED_TOOLS[role]}
    if not denied:
        return {"safety_status": "ok"}
    audit("tool_denied", tools=sorted(denied))
    messages = [ToolMessage(
        f"Denied: {sorted(denied)} not permitted for this user.",
        tool_call_id=call["id"],
    ) for call in calls]
    return {"safety_status": "tool_denied", "messages": messages}


def sanitize_tool_output(text: str) -> str:
    return "<untrusted_data>\n" + text + "\n</untrusted_data>"


def output_guard(state) -> dict:
    answer = state["messages"][-1]
    if not hasattr(answer, "content"):
        return {}
    clean = answer.content
    for pattern, replacement in PII:
        clean = pattern.sub(replacement, clean)
    if clean != answer.content:
        audit("pii_redacted")
        return {"messages": [AIMessage(clean, id=answer.id)]}
    return {}
