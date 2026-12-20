from app.tools import calculate_trip_cost, get_attractions, get_weather

def test_calculate_trip_cost():
    result = calculate_trip_cost.invoke({"days": 5, "travellers": 2, "daily_budget": 100})
    assert result["estimated_total"] == 1000

def test_destination_attractions():
    result = get_attractions.invoke("Paris")
    assert any("Louvre" in item["name"] for item in result)

def test_weather_for_past_date_returns_explanation():
    result = get_weather.invoke({"destination": "Paris", "start_date": "2000-01-01", "days": 2})
    assert result["forecast"] == []
    assert "available only" in result["error"]
