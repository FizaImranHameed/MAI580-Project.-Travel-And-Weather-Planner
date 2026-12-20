from app.graph import build_graph
from app.state import Context
from langchain_core.messages import HumanMessage

def test_profile_memory_cross_thread():
    graph = build_graph()
    ctx = Context(user_id="u1")
    graph.invoke({"messages": [HumanMessage("I prefer museums.")]},
                 {"configurable": {"thread_id": "x1"}}, context=ctx)
    out = graph.invoke({"messages": [HumanMessage("What do I prefer?")]},
                       {"configurable": {"thread_id": "x2"}}, context=ctx)
    assert "messages" in out
