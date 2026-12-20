import json
import statistics
from pathlib import Path

from langchain_core.messages import HumanMessage
from pydantic import BaseModel

from app.graph import build_graph
from app.monitor import run_traced
from app.state import Context
from app.llm import model


class Verdict(BaseModel):
    correct: bool
    reason: str


judge = model.with_structured_output(Verdict)


def judge_answer(question, reference, answer):
    verdict = judge.invoke(
        "Mark correct only if the answer agrees with the reference. "
        f"QUESTION: {question}\nREFERENCE: {reference}\nANSWER: {answer}"
    )
    return verdict


def evaluate(version="v001"):
    graph = build_graph()
    rows = []
    for index, line in enumerate(Path("eval/testset.jsonl").read_text().splitlines()):
        if not line.strip():
            continue
        case = json.loads(line)
        run = run_traced(
            graph,
            {"messages": [HumanMessage(case["input"])]},
            {"configurable": {"thread_id": f"eval-{version}-{index}"}},
            Context(user_id="eval"),
            log=f"eval/traces_{version}.jsonl",
        )
        called = [call["name"] for call in run["tool_calls"]]
        rows.append({
            "id": case["id"],
            "route_ok": run["route"] == case["route"],
            "tools_ok": set(called) == set(case["tools"]),
            "correct": judge_answer(case["input"], case["reference"], run["answer"] or "").correct,
            "latency": run["latency_s"],
            "cost": run["cost_usd"],
        })
    summary = {
        key: round(statistics.mean(row[key] for row in rows), 3)
        for key in ["route_ok", "tools_ok", "correct", "latency", "cost"]
    }
    Path(f"eval/results_{version}.json").write_text(
        json.dumps({"version": version, "summary": summary, "rows": rows}, indent=2)
    )
    return summary


if __name__ == "__main__":
    print(evaluate())
