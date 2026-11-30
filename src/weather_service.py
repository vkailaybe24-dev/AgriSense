"""Open-Meteo geocoding, live weather telemetry, and 7-day agro-forecast client (with MET Norway & Nominatim backups)."""

from __future__ import annotations

import time
from collections import defaultdict
from datetime import date, timedelta
from typing import Any

import httpx

OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
MET_NORWAY_URL = "https://api.met.no/weatherapi/locationforecast/2.0/compact"
NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"

REQUEST_HEADERS = {
    "User-Agent": "AgriSenseAI/1.0 (https://github.com/vkailaybe24-dev/AgriSense)",
    "Accept": "application/json",
}

PRESET_LOCATIONS: dict[str, dict[str, float]] = {
    "Patiala, Punjab": {"lat": 30.3398, "lon": 76.3869, "elevation": 251.0},
    "Ludhiana, Punjab": {"lat": 30.9010, "lon": 75.8573, "elevation": 247.0},
    "Karnal, Haryana": {"lat": 29.6857, "lon": 76.9905, "elevation": 245.0},
    "Nashik, Maharashtra": {"lat": 19.9975, "lon": 73.7898, "elevation": 584.0},
    "Pune, Maharashtra": {"lat": 18.5204, "lon": 73.8567, "elevation": 560.0},
    "Coimbatore, Tamil Nadu": {"lat": 11.0168, "lon": 76.9558, "elevation": 411.0},
}


def _build_fallback_weather() -> dict[str, Any]:
    """Return realistic fallback telemetry and a 7-day forecast when all live APIs are unreachable."""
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
        "provider": "Offline Fallback",
    }


def _search_open_meteo_geo(cleaned: str, count: int) -> list[dict[str, Any]]:
    params = {
        "name": cleaned,
        "count": int(count),
        "language": "en",
        "format": "json",
    }
    response = httpx.get(GEOCODING_URL, params=params, headers=REQUEST_HEADERS, timeout=8.0)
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
    parsed.sort(key=lambda loc: loc["country"].lower() != "india")
    return parsed


def _search_nominatim(cleaned: str, count: int) -> list[dict[str, Any]]:
    params = {
        "q": cleaned,
        "format": "json",
        "addressdetails": 1,
        "limit": int(count),
    }
    response = httpx.get(NOMINATIM_URL, params=params, headers=REQUEST_HEADERS, timeout=8.0)
    response.raise_for_status()
    raw_results = response.json() or []

    parsed: list[dict[str, Any]] = []
    for item in raw_results:
        addr = item.get("address") or {}
        name = str(
            addr.get("city")
            or addr.get("town")
            or addr.get("village")
            or addr.get("county")
            or item.get("name")
            or cleaned
        ).strip()
        admin1 = str(addr.get("state") or addr.get("state_district") or "").strip()
        country = str(addr.get("country") or "").strip()
        display_parts = [part for part in (name, admin1, country) if part]
        display_name = ", ".join(display_parts) if display_parts else str(item.get("display_name", cleaned))
        parsed.append(
            {
                "display_name": display_name,
                "name": name,
                "admin1": admin1,
                "country": country,
                "lat": float(item["lat"]),
                "lon": float(item["lon"]),
                "elevation": 0.0,
                "timezone": "auto",
            }
        )
    parsed.sort(key=lambda loc: loc["country"].lower() != "india")
    return parsed


def search_locations(query: str, count: int = 8) -> list[dict[str, Any]]:
    """Search global cities, districts, or postal/PIN codes via Open-Meteo (Nominatim backup)."""
    cleaned = query.strip()
    if not cleaned:
        return []

    try:
        results = _search_open_meteo_geo(cleaned, count)
        if results:
            return results
    except (httpx.HTTPError, KeyError, TypeError, ValueError):
        pass

    try:
        return _search_nominatim(cleaned, count)
    except (httpx.HTTPError, KeyError, TypeError, ValueError):
        return []


def _fetch_open_meteo(lat: float, lon: float) -> dict[str, Any]:
    """Fetch live weather + 7-day forecast from Open-Meteo with 1 transient retry."""
    params = {
        "latitude": float(lat),
        "longitude": float(lon),
        "current": "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m",
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum",
        "forecast_days": 7,
        "timezone": "auto",
    }
    last_exc: Exception | None = None
    for attempt in range(2):
        try:
            response = httpx.get(OPEN_METEO_URL, params=params, headers=REQUEST_HEADERS, timeout=8.0)
            if response.status_code in (429, 502, 503, 504) and attempt == 0:
                time.sleep(0.6)
                continue
            response.raise_for_status()
            payload = response.json()

            current = payload["current"]
            daily = payload["daily"]
            daily_forecast = [
                {
                    "date": str(d),
                    "temp_max": round(float(tmax), 1),
                    "temp_min": round(float(tmin), 1),
                    "rain_mm": round(float(rain or 0.0), 1),
                }
                for d, tmax, tmin, rain in zip(
                    daily["time"],
                    daily["temperature_2m_max"],
                    daily["temperature_2m_min"],
                    daily["precipitation_sum"],
                )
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
                "provider": "Open-Meteo",
            }
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
            last_exc = exc
            if attempt == 0:
                time.sleep(0.4)
    raise RuntimeError(f"Open-Meteo request failed: {last_exc}")


def _fetch_met_norway(lat: float, lon: float) -> dict[str, Any]:
    """Fetch live weather + 7-day forecast from MET Norway (no API key, cloud-IP friendly)."""
    params = {"lat": round(float(lat), 4), "lon": round(float(lon), 4)}
    response = httpx.get(MET_NORWAY_URL, params=params, headers=REQUEST_HEADERS, timeout=8.0)
    response.raise_for_status()
    payload = response.json()

    timeseries = payload["properties"]["timeseries"]
    if not timeseries:
        raise ValueError("Empty timeseries from MET Norway")

    first_data = timeseries[0]["data"]
    instant = first_data["instant"]["details"]
    cur_rain = float(
        (first_data.get("next_1_hours") or {}).get("details", {}).get("precipitation_amount")
        or (first_data.get("next_6_hours") or {}).get("details", {}).get("precipitation_amount")
        or 0.0
    )

    coords = (payload.get("geometry") or {}).get("coordinates") or []
    elevation = float(coords[2]) if len(coords) >= 3 and coords[2] is not None else 0.0

    # Aggregate timeseries into daily min/max temp and non-overlapping precipitation totals.
    by_day_temps: dict[str, list[float]] = defaultdict(list)
    by_day_rain_1h: dict[str, float] = defaultdict(float)
    by_day_rain_6h: dict[str, float] = defaultdict(float)
    by_day_has_1h: set[str] = set()

    for entry in timeseries:
        day_str = str(entry["time"])[:10]
        data = entry["data"]
        temp_val = data.get("instant", {}).get("details", {}).get("air_temperature")
        if temp_val is not None:
            by_day_temps[day_str].append(float(temp_val))

        n1 = (data.get("next_1_hours") or {}).get("details", {}).get("precipitation_amount")
        n6 = (data.get("next_6_hours") or {}).get("details", {}).get("precipitation_amount")
        if n1 is not None:
            by_day_has_1h.add(day_str)
            by_day_rain_1h[day_str] += float(n1)
        elif n6 is not None:
            by_day_rain_6h[day_str] += float(n6)

    daily_forecast: list[dict[str, Any]] = []
    for day_str in sorted(by_day_temps.keys())[:7]:
        temps = by_day_temps[day_str]
        rain_total = by_day_rain_1h[day_str] if day_str in by_day_has_1h else by_day_rain_6h[day_str]
        daily_forecast.append(
            {
                "date": day_str,
                "temp_max": round(max(temps), 1),
                "temp_min": round(min(temps), 1),
                "rain_mm": round(rain_total, 1),
            }
        )

    return {
        "temperature": round(float(instant["air_temperature"]), 1),
        "humidity": round(float(instant["relative_humidity"]), 1),
        "precipitation": round(cur_rain, 1),
        "wind_speed": round(float(instant.get("wind_speed") or 0.0) * 3.6, 1),
        "elevation": elevation,
        "timezone": "UTC",
        "daily_forecast": daily_forecast,
        "weekly_rain_sum": round(sum(day["rain_mm"] for day in daily_forecast), 1),
        "source": "live",
        "provider": "MET Norway",
    }


def fetch_live_weather(lat: float, lon: float) -> dict[str, Any]:
    """Fetch current weather & 7-day forecast (Open-Meteo primary, MET Norway backup)."""
    try:
        return _fetch_open_meteo(lat, lon)
    except Exception:
        pass

    try:
        return _fetch_met_norway(lat, lon)
    except Exception:
        return _build_fallback_weather()
