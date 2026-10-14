from langchain_core.messages import HumanMessage
from app import graph
for update in graph.stream({"messages": [HumanMessage("Can I take 21 credits?")]},
                           stream_mode="updates"):
    print(update)          # {"analyze": {...}} then {"generate": {...}} ...