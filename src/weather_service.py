"""Open-Meteo geocoding, live weather telemetry, and 7-day agro-forecast client."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import httpx

OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"

PRESET_LOCATIONS: dict[str, dict[str, float]] = {
    "Patiala, Punjab": {"lat": 30.3398, "lon": 76.3869, "elevation": 251.0},
    "Ludhiana, Punjab": {"lat": 30.9010, "lon": 75.8573, "elevation": 247.0},
    "Karnal, Haryana": {"lat": 29.6857, "lon": 76.9905, "elevation": 245.0},
    "Nashik, Maharashtra": {"lat": 19.9975, "lon": 73.7898, "elevation": 584.0},
    "Pune, Maharashtra": {"lat": 18.5204, "lon": 73.8567, "elevation": 560.0},
    "Coimbatore, Tamil Nadu": {"lat": 11.0168, "lon": 76.9558, "elevation": 411.0},
}


def _build_fallback_weather() -> dict[str, Any]:
    """Return realistic fallback telemetry and a 7-day forecast when offline."""
    today = date.today()
    daily_forecast = [
        {
            "date": (today + timedelta(days=offset)).isoformat(),
            "temp_max": 29.0,
            "temp_min": 18.0,
            "rain_mm": 0.0,
        }
        for offset in range(7)
    ]
    return {
        "temperature": 26.0,
        "humidity": 65.0,
        "precipitation": 0.0,
        "wind_speed": 8.5,
        "elevation": 0.0,
        "timezone": "auto",
        "daily_forecast": daily_forecast,
        "weekly_rain_sum": 0.0,
        "source": "fallback",
    }


def search_locations(query: str, count: int = 8) -> list[dict[str, Any]]:
    """Search global cities, districts, or postal/PIN codes via Open-Meteo Geocoding."""
    cleaned = query.strip()
    if not cleaned:
        return []

    params = {
        "name": cleaned,
        "count": int(count),
        "language": "en",
        "format": "json",
    }
    try:
        response = httpx.get(GEOCODING_URL, params=params, timeout=5.0)
        response.raise_for_status()
        payload = response.json()
        raw_results = payload.get("results") or []

        parsed: list[dict[str, Any]] = []
        for item in raw_results:
            name = str(item.get("name", "")).strip()
            admin1 = str(item.get("admin1", "")).strip()
            country = str(item.get("country", "")).strip()
            display_parts = [part for part in (name, admin1, country) if part]
            parsed.append(
                {
                    "display_name": ", ".join(display_parts),
                    "name": name,
                    "admin1": admin1,
                    "country": country,
                    "lat": float(item["latitude"]),
                    "lon": float(item["longitude"]),
                    "elevation": float(item.get("elevation") or 0.0),
                    "timezone": str(item.get("timezone") or "auto"),
                }
            )

        # Prioritize Indian locations first while keeping worldwide matches in order.
        parsed.sort(key=lambda loc: loc["country"].lower() != "india")
        return parsed
    except (httpx.HTTPError, KeyError, TypeError, ValueError):
        return []


def fetch_live_weather(lat: float, lon: float) -> dict[str, Any]:
    """Fetch current weather and 7-day agricultural forecast from Open-Meteo."""
    params = {
        "latitude": float(lat),
        "longitude": float(lon),
        "current": "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m",
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum",
        "forecast_days": 7,
        "timezone": "auto",
    }
    try:
        response = httpx.get(OPEN_METEO_URL, params=params, timeout=5.0)
        response.raise_for_status()
        payload = response.json()

        current = payload["current"]
        daily = payload["daily"]
        dates = daily["time"]
        t_max_list = daily["temperature_2m_max"]
        t_min_list = daily["temperature_2m_min"]
        rain_list = daily["precipitation_sum"]

        daily_forecast = [
            {
                "date": str(d),
                "temp_max": round(float(tmax), 1),
                "temp_min": round(float(tmin), 1),
                "rain_mm": round(float(rain or 0.0), 1),
            }
            for d, tmax, tmin, rain in zip(dates, t_max_list, t_min_list, rain_list)
        ]

        return {
            "temperature": float(current["temperature_2m"]),
            "humidity": float(current["relative_humidity_2m"]),
            "precipitation": float(current["precipitation"]),
            "wind_speed": float(current.get("wind_speed_10m") or 0.0),
            "elevation": float(payload.get("elevation") or 0.0),
            "timezone": str(payload.get("timezone") or "auto"),
            "daily_forecast": daily_forecast,
            "weekly_rain_sum": round(sum(day["rain_mm"] for day in daily_forecast), 1),
            "source": "live",
        }
    except (httpx.HTTPError, KeyError, TypeError, ValueError):
        return _build_fallback_weather()
