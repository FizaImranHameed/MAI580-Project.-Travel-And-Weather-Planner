"""Plan-then-execute with replanning."""

from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from app.llm import model
from app.state import State


class Plan(BaseModel):
    steps: list[str] = Field(description="Ordered, concrete travel-planning steps")


class Decision(BaseModel):
    done: bool
    final_answer: str | None = None
    remaining_steps: list[str] = []


planner_llm = model.with_structured_output(Plan)
replanner_llm = model.with_structured_output(Decision)


def planner(state: State) -> dict:
    plan = planner_llm.invoke([
        SystemMessage("Break the request into at most 6 concrete steps."),
        state["messages"][-1],
    ])
    return {"plan": plan.steps}


def make_executor(react_graph):
    def executor(state: State) -> dict:
        step = state["plan"][0]
        out = react_graph.invoke({"messages": [HumanMessage(step)]})
        return {"past_steps": [(step, out["messages"][-1].content)]}
    return executor


def replanner(state: State) -> dict:
    decision = replanner_llm.invoke([
        SystemMessage(
            f"Original request: {state['messages'][-1].content}\n"
            f"Plan: {state['plan']}\nCompleted: {state.get('past_steps', [])}\n"
            "If fully answered, set done=true and give final_answer. "
            "Otherwise list only remaining steps."
        )
    ])
    if decision.done:
        return {"plan": [], "messages": [AIMessage(decision.final_answer or "")]
                }
    return {"plan": decision.remaining_steps}


def should_continue(state: State) -> str:
    return "executor" if state.get("plan") else "__end__"
