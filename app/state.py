import operator
from dataclasses import dataclass
from typing import Annotated
from langgraph.graph import MessagesState

class State(MessagesState):
    user_input: str
    analysis: str
    draft_itinerary: str
    intent: str
    complexity: str
    profile: dict
    retrieved_docs: list[dict]
    plan: list[str]
    past_steps: Annotated[list[tuple[str, str]], operator.add]
    evaluation_score: float
    critique: list[str]
    retry_count: int
    safety_status: str

@dataclass
class Context:
    user_id: str = "anonymous"