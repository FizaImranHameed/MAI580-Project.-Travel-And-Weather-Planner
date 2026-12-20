from langchain_core.messages import HumanMessage
from app.graph import build_graph
from app.monitor import run_traced
from app.state import Context

def test_trace_written(tmp_path):
    log = tmp_path / "trace.jsonl"
    graph = build_graph()
    run = run_traced(
        graph,
        {"messages": [HumanMessage("What is the cancellation policy?")]},
        {"configurable": {"thread_id": "trace-test"}},
        Context(user_id="u1"),
        log=log,
    )
    assert run["status"] in {"ok", "error"}
    assert log.exists()
