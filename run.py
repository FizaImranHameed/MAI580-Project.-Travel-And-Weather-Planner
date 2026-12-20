import os
import sys
import uuid

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from app.graph import build_graph
from app.state import Context


user_id = os.getenv("TRAVEL_USER_ID", "").strip() or input("user id> ").strip() or "anonymous"
context = Context(user_id=user_id)

with SqliteSaver.from_conn_string("travel.db") as saver:
    graph = build_graph(checkpointer=saver)
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}
    print("Travel and Weather Planner. Commands: /new, /forget, exit")

    while True:
        question = input("you> ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if question == "/new":
            thread_id = str(uuid.uuid4())
            config = {"configurable": {"thread_id": thread_id}}
            print("Started new conversation thread.")
            continue
        if question == "/forget":
            if getattr(graph.store, "delete", None):
                graph.store.delete(("travelers", user_id), "profile")
            print("Saved profile forgotten.")
            continue
        if not question:
            continue

        print("agent> thinking...", flush=True)
        try:
            result = graph.invoke(
                {"messages": [HumanMessage(question)]},
                config,
                context=context,
            )
        except Exception as exc:
            print(f"agent> Sorry, I couldn't complete that request. Details: {exc}", flush=True)
            print(f"Request error: {exc!r}", file=sys.stderr, flush=True)
            continue
        while "__interrupt__" in result:
            request = result["__interrupt__"][0].value
            print("APPROVAL NEEDED:", request)
            answer = input("approve / reject / edit? ").strip().lower()
            if answer == "edit":
                destination = input("edited destination> ").strip()
                tool_calls = [
                    {"name": "mock_book_trip",
                     "args": {"destination": destination, "date": "2026-12-21", "travellers": 1},
                     "id": "edited"}
                ]
                resume = {"action": "edit", "tool_calls": tool_calls}
            elif answer == "reject":
                resume = {"action": "reject", "reason": "Rejected in chat"}
            else:
                resume = {"action": "approve"}
            result = graph.invoke(Command(resume=resume), config, context=context)
        print("agent>", result["messages"][-1].content)