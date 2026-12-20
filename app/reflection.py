"""Evidence validation and bounded recovery."""

from langchain_core.messages import AIMessage, HumanMessage
from pydantic import BaseModel
from langgraph.config import get_stream_writer
from app.llm import model

MAX_RETRIES = 2


class Check(BaseModel):
    supported: bool
    problems: list[str]


validator = model.with_structured_output(Check)


def validate(state) -> dict:
    evidence = [m.content for m in state["messages"] if getattr(m, "type", "") == "tool"]
    evidence += [d["text"] for d in state.get("retrieved_docs", [])]
    answer = state["messages"][-1].content
    check = validator.invoke(
        "Is every factual claim in this answer supported by the evidence?\n"
        f"EVIDENCE:\n{evidence}\n\nANSWER:\n{answer}"
    )
    return {"evaluation_score": 1.0 if check.supported else 0.0,
            "critique": check.problems}


def route_after_validate(state) -> str:
    if state.get("evaluation_score", 1.0) == 1.0:
        return "respond"
    if state.get("retry_count", 0) < MAX_RETRIES:
        return "add_critique"
    return "abstain"


def add_critique(state) -> dict:
    try:
        get_stream_writer()({"event": "retry", "retry_count": state.get("retry_count", 0) + 1})
    except Exception:
        pass
    return {"retry_count": state.get("retry_count", 0) + 1,
            "messages": [HumanMessage(
                "Your previous answer had unsupported claims: "
                f"{state.get('critique', [])}. Use tools or sources to fix them, "
                "or say what you cannot confirm."
            )]}


def abstain(state) -> dict:
    try:
        get_stream_writer()({"event": "abstain"})
    except Exception:
        pass
    return {"messages": [AIMessage(
        "I could not verify an answer to this request. Please consult a qualified travel advisor."
    )]}


def respond(state) -> dict:
    return {}
