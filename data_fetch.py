"""
data_fetch.py
Fetches current weather + a short forecast for a given lat/lon using the
OpenWeather API. If no API key is configured (or the call fails), it
falls back to randomized-but-plausible mock data so the rest of the
pipeline (and the dashboard) keeps working during development/demo.

Set your key as an environment variable:
    export OPENWEATHER_API_KEY="your_key_here"
Get a free key at https://openweathermap.org/api
"""

import os
import random
import requests

OPENWEATHER_API_KEY = os.environ.get("OPENWEATHER_API_KEY", "")
BASE_URL = "https://api.openweathermap.org/data/2.5/weather"


def _mock_weather(lat, lon):
    """Deterministic-ish mock so demo data doesn't jump around wildly."""
    seed = int(abs(lat * 1000 + lon * 1000)) % 1000
    rng = random.Random(seed + random.randint(0, 5))  # small variation each call
    return {
        "temperature": round(rng.uniform(18, 42), 1),
        "humidity": round(rng.uniform(30, 95), 1),
        "wind_speed": round(rng.uniform(1, 25), 1),
        "rainfall": round(max(0, rng.gauss(5, 8)), 1),   # mm, last 1h (mocked)
        "pressure": round(rng.uniform(995, 1015), 1),
        "source": "mock",
    }


def fetch_weather(lat: float, lon: float) -> dict:
    """
    Returns a dict with: temperature (C), humidity (%), wind_speed (m/s),
    rainfall (mm), pressure (hPa), source ("live" or "mock").
    """
    if not OPENWEATHER_API_KEY:
        return _mock_weather(lat, lon)

    try:
        resp = requests.get(
            BASE_URL,
            params={
                "lat": lat,
                "lon": lon,
                "appid": OPENWEATHER_API_KEY,
                "units": "metric",
            },
            timeout=8,
        )
        resp.raise_for_status()
        data = resp.json()

        rainfall = 0.0
        if "rain" in data:
            rainfall = data["rain"].get("1h", data["rain"].get("3h", 0.0))

        return {
            "temperature": data["main"]["temp"],
            "humidity": data["main"]["humidity"],
            "wind_speed": data["wind"]["speed"],
            "rainfall": rainfall,
            "pressure": data["main"]["pressure"],
            "source": "live",
        }
    except Exception as e:
        print(f"[data_fetch] OpenWeather call failed ({e}); using mock data.")
        return _mock_weather(lat, lon)


def fetch_all_states(states: list) -> dict:
    """states: list of {"name","lat","lon"} dicts -> {state_name: weather_dict}"""
    results = {}
    for s in states:
        results[s["name"]] = fetch_weather(s["lat"], s["lon"])
    return results
