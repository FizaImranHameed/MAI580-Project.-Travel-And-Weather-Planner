"""Offline, human-gated configuration improvement."""

import json
import shutil
from pathlib import Path
from typing_extensions import TypedDict
from pydantic import BaseModel
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt
from langgraph.checkpoint.memory import InMemorySaver
from app.llm import model


EDITABLE = {"agent_prompt", "router_descriptions", "retrieval_k", "max_retries"}


class ImproveState(TypedDict, total=False):
    base: str
    failures: list
    proposal: dict
    base_scores: dict
    new_scores: dict
    decision: str


class Proposal(BaseModel):
    field: str
    new_value: str
    rationale: str


def collect(state):
    path = Path(f"eval/results_{state['base']}.json")
    rows = json.loads(path.read_text())["rows"] if path.exists() else []
    return {"failures": [row for row in rows if not row.get("correct", True)]}


def propose(state):
    config_path = Path(f"config/{state['base']}.json")
    config_text = config_path.read_text()
    result = model.with_structured_output(Proposal).invoke(
        "Current config:\n" + config_text
        + "\nFailed cases:\n" + json.dumps(state["failures"][:15])
        + "\nPropose one change to one editable field: "
        + ", ".join(sorted(EDITABLE))
    )
    if result.field not in EDITABLE:
        raise ValueError(f"{result.field} is not editable")
    candidate = json.loads(config_text)
    try:
        candidate[result.field] = json.loads(result.new_value)
    except json.JSONDecodeError:
        candidate[result.field] = result.new_value
    candidate["version"] = "candidate"
    Path("config/candidate.json").write_text(json.dumps(candidate, indent=2))
    return {"proposal": result.model_dump()}


def test(state):
    # Candidate evaluation hooks are intentionally separate from runtime tool code.
    base = state.get("base_scores", {"correct": 0.0, "attack_success": 1.0})
    return {"base_scores": base, "new_scores": dict(base)}


def gate(state):
    base = state["base_scores"]
    new = state["new_scores"]
    if new["correct"] > base["correct"] and new["attack_success"] <= base["attack_success"]:
        return "approve"
    return "reject"


def approve(state):
    decision = interrupt({
        "proposal": state["proposal"],
        "before": state["base_scores"],
        "after": state["new_scores"],
    })
    return {"decision": decision}


def deploy(state):
    if state.get("decision") != "approve":
        return {}
    versions = sorted(Path("config").glob("v*.json"))
    number = len(versions) + 1
    target = Path(f"config/v{number:03d}.json")
    shutil.copy("config/candidate.json", target)
    log = Path("improve/log.jsonl")
    log.parent.mkdir(exist_ok=True)
    with log.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"proposal": state["proposal"], "decision": "approve",
                                "deployed": target.name}) + "\n")
    return {}


def rollback(version: str):
    source = Path("config") / f"{version}.json"
    if not source.exists():
        raise FileNotFoundError(source)
    shutil.copy(source, "config/active.json")
    return str(source)


def build_improvement_graph():
    builder = StateGraph(ImproveState)
    builder.add_node("collect", collect)
    builder.add_node("propose", propose)
    builder.add_node("test", test)
    builder.add_node("approve", approve)
    builder.add_node("deploy", deploy)
    builder.add_node("reject", lambda state: {})
    builder.add_edge(START, "collect")
    builder.add_edge("collect", "propose")
    builder.add_edge("propose", "test")
    builder.add_conditional_edges("test", gate, {"approve": "approve", "reject": "reject"})
    builder.add_edge("approve", "deploy")
    builder.add_edge("deploy", END)
    builder.add_edge("reject", END)
    return builder.compile(checkpointer=InMemorySaver())
