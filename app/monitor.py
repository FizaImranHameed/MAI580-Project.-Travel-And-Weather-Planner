"""JSONL tracing for runs."""

import json
import time
import uuid
from pathlib import Path

PRICE_PER_1M = {"input": 0.40, "output": 1.60}


def run_traced(graph, inputs, config, context=None, log="eval/traces.jsonl"):
    run = {"run_id": str(uuid.uuid4()), "input": inputs["messages"][-1].content,
           "nodes": [], "tool_calls": [], "events": [], "tokens_in": 0,
           "tokens_out": 0}
    start = time.perf_counter()
    try:
        for mode, chunk in graph.stream(
            inputs, config, context=context, stream_mode=["updates", "custom"]
        ):
            if mode == "custom":
                run["events"].append(chunk)
                continue
            for node, update in chunk.items():
                run["nodes"].append(node)
                if not isinstance(update, dict):
                    continue
                for message in update.get("messages", []):
                    usage = getattr(message, "usage_metadata", None) or {}
                    run["tokens_in"] += usage.get("input_tokens", 0)
                    run["tokens_out"] += usage.get("output_tokens", 0)
                    run["tool_calls"].extend(
                        {"name": c["name"], "args": c["args"]}
                        for c in getattr(message, "tool_calls", [])
                    )
        run["status"] = "ok"
    except Exception as exc:
        run["status"] = "error"
        run["error"] = repr(exc)
    run["latency_s"] = round(time.perf_counter() - start, 3)
    run["cost_usd"] = round(
        run["tokens_in"] / 1e6 * PRICE_PER_1M["input"]
        + run["tokens_out"] / 1e6 * PRICE_PER_1M["output"], 5
    )
    state = graph.get_state(config).values
    run["route"] = state.get("intent")
    run["answer"] = state["messages"][-1].content if state.get("messages") else None
    Path(log).parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(run) + "\n")
    return run
