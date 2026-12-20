from langchain_core.messages import HumanMessage
from app.graph import build_graph

def test_memory_threads_exist():
    graph = build_graph()
    first = graph.invoke({"messages": [HumanMessage("My name is Sara.")]},
                         {"configurable": {"thread_id": "a"}})
    second = graph.invoke({"messages": [HumanMessage("Hello.")]},
                          {"configurable": {"thread_id": "b"}})
    assert "messages" in first and "messages" in second
