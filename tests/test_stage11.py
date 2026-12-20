from app.graph import build_graph
from app.state import Context
from langchain_core.messages import HumanMessage

def test_write_action_pauses():
    graph = build_graph()
    out = graph.invoke(
        {"messages": [HumanMessage("Book a mock trip to Paris for 2 people on 2026-12-21.")]},
        {"configurable": {"thread_id": "hitl-test"}},
        context=Context(user_id="u1"),
    )
    assert "__interrupt__" in out
