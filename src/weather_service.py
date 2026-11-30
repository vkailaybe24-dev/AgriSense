"""Live Open-Meteo weather telemetry client for AgriSense AI."""

from __future__ import annotations

import httpx

OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"

PRESET_LOCATIONS: dict[str, dict[str, float]] = {
    "Patiala, Punjab": {"lat": 30.3398, "lon": 76.3869},
    "Ludhiana, Punjab": {"lat": 30.9010, "lon": 75.8573},
    "Karnal, Haryana": {"lat": 29.6857, "lon": 76.9905},
    "Nashik, Maharashtra": {"lat": 19.9975, "lon": 73.7898},
    "Pune, Maharashtra": {"lat": 18.5204, "lon": 73.8567},
    "Coimbatore, Tamil Nadu": {"lat": 11.0168, "lon": 76.9558},
}

FALLBACK_WEATHER: dict[str, float | str] = {
    "temperature": 26.0,
    "humidity": 65.0,
    "precipitation": 0.0,
    "source": "fallback",
}


def fetch_live_weather(lat: float, lon: float) -> dict[str, float | str]:
    """Fetch live temperature, relative humidity, and precipitation from Open-Meteo."""
    params = {
        "latitude": float(lat),
        "longitude": float(lon),
        "current": "temperature_2m,relative_humidity_2m,precipitation",
    }
    try:
        response = httpx.get(OPEN_METEO_URL, params=params, timeout=5.0)
        response.raise_for_status()
        payload = response.json()
        current = payload["current"]
        return {
            "temperature": float(current["temperature_2m"]),
            "humidity": float(current["relative_humidity_2m"]),
            "precipitation": float(current["precipitation"]),
            "source": "live",
        }
    except (httpx.HTTPError, KeyError, TypeError, ValueError):
        return dict(FALLBACK_WEATHER)
