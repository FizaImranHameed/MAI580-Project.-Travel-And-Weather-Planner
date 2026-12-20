from app.planning import should_continue

def test_planner_stop_condition():
    assert should_continue({"plan": ["Find flights"]}) == "executor"
    assert should_continue({"plan": []}) == "__end__"
