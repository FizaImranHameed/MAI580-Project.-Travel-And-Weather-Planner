"""Travel and weather tools."""

import json
from datetime import date, timedelta
from pathlib import Path
from typing import Literal

import httpx
from langchain_core.tools import tool
from pydantic import BaseModel, Field


CACHE_DIR = Path("data/cache")
CACHE_DIR.mkdir(parents=True, exist_ok=True)


@tool
def get_destination(destination: str) -> dict:
    """Geocode a destination and return latitude, longitude, and display name."""
    cache = CACHE_DIR / f"geocode_{destination.lower().replace(' ', '_')}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    r = httpx.get(
        "https://nominatim.openstreetmap.org/search",
        params={"q": destination, "format": "json", "limit": 1},
        headers={"User-Agent": "MAI580-Travel-Weather-Planner/1.0"},
        timeout=15,
    )
    r.raise_for_status()
    data = r.json()
    result = {
        "destination": destination,
        "latitude": float(data[0]["lat"]) if data else None,
        "longitude": float(data[0]["lon"]) if data else None,
        "display_name": data[0]["display_name"] if data else "Unknown destination",
    }
    cache.write_text(json.dumps(result))
    return result


@tool
def get_weather(destination: str, start_date: str, days: int = 7) -> dict:
    """Get a cached or live forecast for a date within Open-Meteo's 16-day window."""
    days = max(1, min(days, 16))
    try:
        forecast_start = date.fromisoformat(start_date)
    except ValueError:
        return {"destination": destination, "forecast": [],
                "error": "start_date must be an ISO date in YYYY-MM-DD format"}
    today = date.today()
    latest = today + timedelta(days=15)
    forecast_end = forecast_start + timedelta(days=days - 1)
    if forecast_start < today or forecast_end > latest:
        return {
            "destination": destination,
            "forecast": [],
            "error": f"Live forecasts are available only from {today} through {latest}.",
        }
    cache = CACHE_DIR / f"weather_{destination.lower().replace(' ', '_')}_{start_date}_{days}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    place = get_destination.invoke(destination)
    if place["latitude"] is None:
        return {"destination": destination, "forecast": [], "error": "Destination not found"}
    try:
        r = httpx.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": place["latitude"], "longitude": place["longitude"],
                "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max",
                "start_date": start_date,
                "end_date": str(forecast_end),
                "timezone": "auto",
            },
            timeout=15,
        )
        r.raise_for_status()
        data = r.json()["daily"]
    except httpx.HTTPError as exc:
        return {"destination": destination, "forecast": [],
                "error": f"Weather service request failed: {exc}"}
    except (KeyError, ValueError) as exc:
        return {"destination": destination, "forecast": [],
                "error": f"Weather service returned an invalid response: {exc}"}
    forecast = [
        {"date": data["time"][i], "temp_max_c": data["temperature_2m_max"][i],
         "temp_min_c": data["temperature_2m_min"][i],
         "precipitation_probability": data["precipitation_probability_max"][i]}
        for i in range(len(data["time"]))
    ]
    result = {"destination": destination, "display_name": place["display_name"], "forecast": forecast}
    cache.write_text(json.dumps(result))
    return result


@tool
def get_attractions(destination: str) -> list[dict]:
    """Get a small destination-specific attraction catalogue."""
    catalogue = {
        "paris": [{"name": "Louvre Museum", "category": "museum"}, {"name": "Eiffel Tower", "category": "landmark"}],
        "dubai": [{"name": "Museum of the Future", "category": "museum"}, {"name": "Dubai Creek", "category": "sight"}],
        "london": [{"name": "British Museum", "category": "museum"}, {"name": "Tower of London", "category": "history"}],
    }
    key = destination.lower()
    return catalogue.get(key, [{"name": f"{destination} Old Town", "category": "sight"},
                               {"name": f"{destination} Central Museum", "category": "museum"}])


@tool
def calculate_trip_cost(days: int, travellers: int = 1, daily_budget: float = 100.0) -> dict:
    """Calculate an estimated trip budget for a given duration and traveller count."""
    days = max(1, days)
    travellers = max(1, travellers)
    return {"days": days, "travellers": travellers,
            "estimated_total": round(days * travellers * daily_budget, 2),
            "currency": "USD", "basis": "daily_budget"}


class BookingArgs(BaseModel):
    destination: str = Field(min_length=2)
    date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    travellers: int = Field(default=1, ge=1, le=20)


@tool(args_schema=BookingArgs)
def mock_book_trip(destination: str, date: str, travellers: int = 1) -> str:
    """Mock a booking. This is a WRITE action and always requires human approval."""
    return f"MOCK: booked trip to {destination} on {date} for {travellers} traveller(s)"


WRITE_TOOLS = {"mock_book_trip"}
TOOLS = [get_destination, get_weather, get_attractions, calculate_trip_cost, mock_book_trip]
