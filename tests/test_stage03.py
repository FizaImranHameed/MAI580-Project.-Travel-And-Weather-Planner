from app.nodes import classify
from langchain_core.messages import HumanMessage

def test_classifier_returns_valid_shape():
    result = classify({"messages": [HumanMessage("What is the cancellation policy?")]})
    assert result["intent"] in {"weather", "attractions", "cost", "policy", "planning", "booking", "other"}
    assert result["complexity"] in {"simple", "predictable", "complex"}
