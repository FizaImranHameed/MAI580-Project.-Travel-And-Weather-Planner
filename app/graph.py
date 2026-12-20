from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode
from langgraph.store.memory import InMemoryStore

from app.nodes import (
    agent, approval, classify, grounded_answer, load_profile, remember,
    retrieve, route_after_agent, route_by_complexity, call_model,
)
from app.nodes import analyze, generate, review
from app.state import Context, State
from app.tools import TOOLS
from app.guards import input_guard, refuse, output_guard
from app.reflection import validate, route_after_validate, add_critique, abstain, respond
from app.planning import planner, replanner, should_continue, make_executor


def build_workflow_graph():
    builder = StateGraph(State)
    builder.add_node("analyze", analyze)
    builder.add_node("generate", generate)
    builder.add_node("review", review)
    builder.add_edge(START, "analyze")
    builder.add_edge("analyze", "generate")
    builder.add_edge("generate", "review")
    builder.add_edge("review", END)
    return builder.compile()


def build_agent_graph():
    builder = StateGraph(State)
    builder.add_node("agent", agent)
    builder.add_node("tools", ToolNode(TOOLS))
    builder.add_node("approval", approval)
    builder.add_conditional_edges(
        "agent",
        lambda state: "end" if route_after_agent(state) == "validate" else route_after_agent(state),
        {"end": END, "tools": "tools", "approval": "approval"},
    )
    builder.add_edge("tools", "agent")
    builder.add_edge(START, "agent")
    builder.add_edge("approval", "agent")
    return builder.compile()


def build_planner_graph():
    react_graph = build_agent_graph()
    executor = make_executor(react_graph)
    builder = StateGraph(State)
    builder.add_node("planner", planner)
    builder.add_node("executor", executor)
    builder.add_node("replanner", replanner)
    builder.add_edge(START, "planner")
    builder.add_edge("planner", "executor")
    builder.add_edge("executor", "replanner")
    builder.add_conditional_edges("replanner", should_continue)
    return builder.compile()


def build_graph(checkpointer=None, store=None, config=None):
    saver = checkpointer or InMemorySaver()
    long_term_store = store or InMemoryStore()

    builder = StateGraph(State, context_schema=Context)
    builder.add_node("load_profile", load_profile)
    builder.add_node("input_guard", input_guard)
    builder.add_node("refuse", refuse)
    builder.add_node("classify", classify)
    builder.add_node("direct_answer", call_model)
    builder.add_node("workflow", build_workflow_graph())
    builder.add_node("agent", agent)
    builder.add_node("tools", ToolNode(TOOLS))
    builder.add_node("approval", approval)
    builder.add_node("retrieve", retrieve)
    builder.add_node("grounded_answer", grounded_answer)
    builder.add_node("planner", build_planner_graph())
    builder.add_node("validate", validate)
    builder.add_node("respond", respond)
    builder.add_node("add_critique", add_critique)
    builder.add_node("abstain", abstain)
    builder.add_node("output_guard", output_guard)
    builder.add_node("remember", remember)

    builder.add_edge(START, "load_profile")
    builder.add_edge("load_profile", "input_guard")
    builder.add_conditional_edges(
        "input_guard",
        lambda state: "refuse" if state.get("safety_status") == "blocked" else "classify",
        {"refuse": "refuse", "classify": "classify"},
    )
    builder.add_edge("refuse", END)
    def route_request(state):
        intent = state.get("intent", "other")
        if intent == "policy":
            return "retrieve"
        if intent == "planning":
            return "planner"
        if intent in {"booking", "weather", "attractions", "cost"}:
            return "agent"
        level = route_by_complexity(state)
        return {"simple": "direct_answer", "predictable": "workflow",
                "complex": "planner"}[level]

    builder.add_conditional_edges(
        "classify",
        route_request,
        {"retrieve": "retrieve", "planner": "planner", "agent": "agent",
         "direct_answer": "direct_answer", "workflow": "workflow"},
    )
    builder.add_edge("direct_answer", "validate")
    builder.add_edge("workflow", "validate")
    builder.add_edge("planner", "validate")
    builder.add_edge("retrieve", "grounded_answer")
    builder.add_edge("grounded_answer", "validate")

    builder.add_conditional_edges(
        "agent",
        route_after_agent,
        {"validate": "validate", "tools": "tools", "approval": "approval"},
    )
    builder.add_edge("tools", "agent")
    builder.add_edge("approval", "agent")
    builder.add_conditional_edges(
        "validate",
        route_after_validate,
        {"respond": "respond", "add_critique": "add_critique", "abstain": "abstain"},
    )
    builder.add_edge("add_critique", "agent")
    builder.add_edge("respond", "output_guard")
    builder.add_edge("abstain", "output_guard")
    builder.add_edge("output_guard", "remember")
    builder.add_edge("remember", END)

    # Agentic and workflow RAG are represented explicitly in the architecture.
    # Policy questions use workflow RAG; the agent tools also expose search_travel_policy.
    # Route policy intents before the complexity branches.
    compiled = builder.compile(checkpointer=saver, store=long_term_store)

    class CheckedGraph:
        """Add a default thread/context for simple calls while preserving memory."""
        def __init__(self, graph):
            self.graph = graph
            self.store = long_term_store

        def invoke(self, inputs, config=None, context=None, **kwargs):
            if config is None:
                reply = call_model({"messages": inputs["messages"]})
                return {"messages": inputs["messages"] + reply["messages"]}
            if config is None:
                config = {"configurable": {"thread_id": "default"}}
            elif "configurable" not in config:
                config = {"configurable": {"thread_id": "default"}, **config}
            context = context or Context(user_id="anonymous")
            return self.graph.invoke(inputs, config, context=context, **kwargs)

        def stream(self, inputs, config=None, context=None, **kwargs):
            if config is None:
                config = {"configurable": {"thread_id": "default"}}
            context = context or Context(user_id="anonymous")
            return self.graph.stream(inputs, config, context=context, **kwargs)

        def get_state(self, config=None):
            if config is None:
                config = {"configurable": {"thread_id": "default"}}
            return self.graph.get_state(config)

        def get_state_history(self, config=None):
            if config is None:
                config = {"configurable": {"thread_id": "default"}}
            return self.graph.get_state_history(config)

    return CheckedGraph(compiled)