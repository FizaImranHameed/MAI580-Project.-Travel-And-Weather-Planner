from pydantic import BaseModel
from typing import Literal
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.messages import trim_messages
from langgraph.runtime import Runtime
from langgraph.types import interrupt, Command
from app.llm import model
from app.rag import retrieve_docs
from app.state import Context, State
from app.tools import TOOLS, WRITE_TOOLS


model_with_tools = model.bind_tools(TOOLS)


class Classification(BaseModel):
    intent: Literal["weather", "attractions", "cost", "policy", "planning", "booking", "other"]
    complexity: Literal["simple", "predictable", "complex"]


classifier = model.with_structured_output(Classification)


def call_model(state: State) -> dict:
    reply = model.invoke(state["messages"])
    return {"messages": [reply]}


def analyze(state: State) -> dict:
    reply = model.invoke([
        SystemMessage("Restate the travel request in one sentence and list facts needed."),
        state["messages"][-1],
    ])
    return {"analysis": reply.content}


def generate(state: State) -> dict:
    reply = model.invoke([
        SystemMessage("Create a useful first itinerary draft using this analysis: " + state.get("analysis", "")),
        state["messages"][-1],
    ])
    return {"draft_itinerary": reply.content}


def review(state: State) -> dict:
    reply = model.invoke([
        SystemMessage("Review and improve the draft. Keep it concise, practical, and honest."),
        HumanMessage("Draft:\n" + state.get("draft_itinerary", "")),
    ])
    return {"messages": [AIMessage(reply.content)]}


def classify(state: State) -> dict:
    result = classifier.invoke([
        SystemMessage("Classify a travel request. Planning is complex; weather/attractions/cost are simple or predictable."),
        state["messages"][-1],
    ])
    return {"intent": result.intent, "complexity": result.complexity}


def route_by_intent(state: State) -> str:
    return state.get("intent", "other")


def route_by_complexity(state: State) -> str:
    level = state.get("complexity", "simple")
    return level if level in {"simple", "predictable", "complex"} else "simple"


def retrieve(state: State) -> dict:
    docs = retrieve_docs(state["messages"][-1].content)
    return {"retrieved_docs": docs}


def grounded_answer(state: State) -> dict:
    context = "\n\n".join(f"[{d['source']}]\n{d['text']}" for d in state.get("retrieved_docs", []))
    system = SystemMessage(
        "Answer only from the local sources below. Cite each claim with [source]. "
        "If there is no answer, say you do not know.\n\n" + context
    )
    reply = model.invoke([system] + state["messages"])
    return {"messages": [reply]}


def agent(state: State) -> dict:
    recent = trim_messages(state["messages"], strategy="last", max_tokens=3000,
                           token_counter=len, start_on="human", include_system=True)
    profile = state.get("profile", {})
    system = SystemMessage(
        "You are a travel and weather planner. Use tools when useful. "
        "Never invent live weather. Cite local policy sources. "
        "The user's saved profile is " + str(profile)
    )
    reply = model_with_tools.invoke([system] + recent)
    return {"messages": [reply]}


def load_profile(state: State, runtime: Runtime[Context]) -> dict:
    if runtime.store is None or runtime.context is None:
        return {"profile": {}}
    item = runtime.store.get(("travelers", runtime.context.user_id), "profile")
    return {"profile": item.value if item else {}}


def remember(state: State, runtime: Runtime[Context]) -> dict:
    if runtime.store is None:
        return {}
    text = " ".join(str(m.content) for m in state["messages"][-6:])
    old = runtime.store.get(("travelers", runtime.context.user_id), "profile")
    profile = dict(old.value if old else {})
    low = text.lower()
    if "prefer " in low:
        preferences = profile.setdefault("preferences", [])
        sentence = text[low.find("prefer "):]
        preference = sentence.split(".")[0].strip()
        if preference and preference not in preferences:
            preferences.append(preference)
    runtime.store.put(("travelers", runtime.context.user_id), "profile", profile)
    return {"profile": profile}


def route_after_agent(state: State) -> Literal["validate", "approval", "tools"]:
    last = state["messages"][-1]
    calls = getattr(last, "tool_calls", None)
    if not calls:
        return "validate"
    if any(call["name"] in WRITE_TOOLS for call in calls):
        return "approval"
    return "tools"


def approval(state: State) -> Command:
    last = state["messages"][-1]
    print("APPROVAL NODE: requested (runs before and after resume)")
    decision = interrupt({
        "question": "Approve this travel action?",
        "tool_calls": [{"name": c["name"], "args": c["args"]} for c in last.tool_calls],
    })
    if decision["action"] == "approve":
        return Command(goto="tools")
    if decision["action"] == "edit":
        edited = last.model_copy(update={"tool_calls": decision["tool_calls"]})
        return Command(goto="tools", update={"messages": [edited]})
    rejection = [ToolMessage(
        f"Rejected by user: {decision.get('reason', '')}",
        tool_call_id=c["id"],
    ) for c in last.tool_calls]
    return Command(goto="agent", update={"messages": rejection})