from app.graph import build_agent_graph
from app.nodes import route_after_agent
from langchain_core.messages import AIMessage

def test_agent_graph_compiles():
    assert build_agent_graph() is not None

def test_agent_without_tool_calls_routes_to_validation():
    state = {"messages": [AIMessage("Hello!")]}
    assert route_after_agent(state) == "validate"
