from langchain_core.messages import HumanMessage
from app.graph import build_workflow_graph

def test_sequential_workflow():
    out = build_workflow_graph().invoke({"messages": [HumanMessage("Plan two days in Paris.")]})
    assert "draft_itinerary" in out and "analysis" in out
    assert out["messages"][-1].content
