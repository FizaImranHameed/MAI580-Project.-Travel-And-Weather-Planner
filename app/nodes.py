"""Node functions. Each node returns an update (a dict), not the whole state."""
from app.llm import model
from app.state import State


def call_model(state: State) -> dict:
    reply = model.invoke(state["messages"])
    return {"messages": [reply]}

from openai import OpenAI
import os
import requests
from dotenv import load_dotenv

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def get_weather(latitude: float, longitude: float, days: int) -> dict:
    """Get weather forecast from Open-Meteo"""
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,weather_code",
        "timezone": "auto",
        "forecast_days": days
    }
    response = requests.get(url, params=params)
    return response.json()

def get_location_coords(location: str) -> dict:
    """Get coordinates from location name using Nominatim"""
    url = "https://nominatim.openstreetmap.org/search"
    params = {
        "q": location,
        "format": "json",
        "limit": 1
    }
    response = requests.get(url, params=params)
    if response.json():
        data = response.json()[0]
        return {
            "name": data.get("display_name"),
            "latitude": float(data["lat"]),
            "longitude": float(data["lon"])
        }
    return None

def analyze(state: dict) -> dict:
    """Analyze travel request and extract details"""
    prompt = f"""Analyze this travel request:
{state.get('user_input', '')}

Extract:
1. Destination
2. Travel dates (start and end)
3. Number of days
4. Budget
5. Travelers count
6. Preferences (activities, pace, etc)

Return as structured data."""
    
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}]
    )
    
    return {"analysis": response.choices[0].message.content}

def get_weather_data(state: dict) -> dict:
    """Fetch weather for destination"""
    location = state.get('analysis', '')
    coords = get_location_coords(location)
    
    if coords:
        days = 7  # Default to 7 days
        weather = get_weather(coords['latitude'], coords['longitude'], days)
        return {
            "location": coords,
            "weather": weather
        }
    return {"weather": "Location not found"}

def generate(state: dict) -> dict:
    """Generate itinerary with weather data"""
    analysis = state.get('analysis', '')
    weather_info = state.get('weather', {})
    
    prompt = f"""Create a detailed travel itinerary:

Travel Analysis: {analysis}

Weather Data: {str(weather_info)}

Include:
- Day-by-day activities
- Weather-appropriate recommendations
- Best times to visit attractions
- Budget breakdown
- Accommodation suggestions
- Transportation tips"""
    
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}]
    )
    
    return {"itinerary": response.choices[0].message.content}

def save_preferences(state: dict) -> dict:
    """Save user preferences for memory"""
    preferences = {
        "destination": state.get('location', {}).get('name'),
        "budget": state.get('analysis', ''),
        "preferences": state.get('user_input', '')
    }
    # Store in database or file
    return {"preferences_saved": preferences}

def review(state: dict) -> dict:
    """Review itinerary and prepare for approval"""
    itinerary = state.get('itinerary', '')
    
    prompt = f"""Review this travel itinerary for feasibility:

Itinerary: {itinerary}

Check for:
- Realistic timing
- Budget compliance
- Weather issues
- Safety concerns
- Improvement suggestions

Provide a summary and ask if user wants to proceed."""
    
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}]
    )
    
    return {"review": response.choices[0].message.content}

def approval(state: dict) -> dict:
    """Get user approval before booking"""
    return {
        "status": "awaiting_approval",
        "itinerary": state.get('itinerary'),
        "review": state.get('review')
    }

def mock_booking(state: dict) -> dict:
    """Create mock booking confirmation"""
    if state.get('approved'):
        return {
            "booking_confirmed": True,
            "confirmation_number": "TW-" + os.urandom(4).hex().upper(),
            "details": state.get('itinerary')
        }
    return {"booking_confirmed": False}