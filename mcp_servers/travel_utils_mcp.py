"""
travel_utils_mcp.py
-------------------
Local MCP server exposing three travel helpers as tools: weather forecast
(Open-Meteo), currency conversion (Frankfurter), and driving distance
(Nominatim + OSRM). Runs over stdio and is consumed by the main agent graph.
"""

import os
from urllib.parse import quote

import certifi
import requests
from mcp.server.fastmcp import FastMCP

# Ensure TLS certs are found in all environments before any HTTPS calls
os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

mcp = FastMCP("TravelUtilsMCP")

# Shared User-Agent so upstream APIs can identify this client
HEADERS = {"User-Agent": "TripMateAI/2.0 (travel-planner-mcp)"}

# WMO weather interpretation codes -> human-readable descriptions
WMO_CODES = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    71: "Slight snowfall",
    73: "Moderate snowfall",
    75: "Heavy snowfall",
    80: "Slight rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    95: "Thunderstorm",
    96: "Thunderstorm with slight hail",
    99: "Thunderstorm with heavy hail",
}


# ===========================================================================
# Internal helpers
# ===========================================================================

def _geocode_place(place: str) -> dict | None:
    """Resolve a place name to latitude/longitude via OpenStreetMap Nominatim."""
    resp = requests.get(
        "https://nominatim.openstreetmap.org/search",
        params={"q": place, "format": "json", "limit": 1},
        headers=HEADERS,
        timeout=12,
    )
    resp.raise_for_status()
    data = resp.json()
    if not data:
        return None
    top = data[0]
    return {
        "name": top.get("display_name", place),
        "lat": float(top["lat"]),
        "lon": float(top["lon"]),
    }


# ===========================================================================
# MCP Tools
# ===========================================================================

@mcp.tool()
def get_weather_forecast(city: str, days: int = 5) -> str:
    """
    Get a daily weather forecast for any city worldwide (up to 16 days) using Open-Meteo.
    Returns daily min/max temperatures (C), rain probability, and conditions.
    """
    try:
        # Clamp days to Open-Meteo's supported range
        days = max(1, min(int(days), 16))

        # Step 1: geocode the city name into coordinates
        geo_resp = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": city, "count": 1, "language": "en", "format": "json"},
            timeout=12,
        )
        geo_resp.raise_for_status()
        results = geo_resp.json().get("results") or []
        if not results:
            return f"Could not find coordinates for city '{city}'."

        loc = results[0]
        lat, lon = loc["latitude"], loc["longitude"]
        label = f"{loc.get('name', city)}, {loc.get('country', '')}".strip(", ")

        # Step 2: fetch the daily forecast for that location
        w_resp = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max",
                "timezone": "auto",
                "forecast_days": days,
            },
            timeout=12,
        )
        w_resp.raise_for_status()
        daily = w_resp.json().get("daily", {})

        dates = daily.get("time", [])
        t_max = daily.get("temperature_2m_max", [])
        t_min = daily.get("temperature_2m_min", [])
        rain = daily.get("precipitation_probability_max", [])
        codes = daily.get("weather_code", [])

        # Step 3: format the result as one readable line per day
        lines = [f"Weather Forecast for {label} ({len(dates)} days):"]
        for i in range(len(dates)):
            cond = WMO_CODES.get(codes[i], f"Code {codes[i]}")
            lines.append(
                f"- {dates[i]}: {cond} | {t_min[i]}°C – {t_max[i]}°C | Rain chance: {rain[i]}%"
            )
        return "\n".join(lines)
    except Exception as e:
        return f"Weather lookup failed for '{city}': {e}"


@mcp.tool()
def convert_currency(
        amount: float,
        from_currency: str,
        to_currency: str = "INR",
    ) -> str:
        """
        Convert an amount between currencies using live exchange rates (Frankfurter API).
        Use standard 3-letter ISO codes like USD, EUR, JPY, AED, IDR, THB, INR.
        """
        try:
            src = from_currency.strip().upper()
            dst = to_currency.strip().upper()

            # Same currency => no API call needed
            if src == dst:
                return f"{amount:,.2f} {src} = {amount:,.2f} {dst} (1:1)"

            resp = requests.get(
                "https://api.frankfurter.dev/v1/latest",
                params={"amount": amount, "from": src, "to": dst},
                timeout=12,
            )
            resp.raise_for_status()
            data = resp.json()
            converted = data.get("rates", {}).get(dst)
            if converted is None:
                return f"Conversion rate not available for {src} -> {dst}."

            # Include both total and unit rate for easier reasoning downstream
            rate_date = data.get("date", "latest")
            unit_rate = converted / amount if amount else 0
            return (
                f"{amount:,.2f} {src} = {converted:,.2f} {dst} "
                f"(1 {src} ≈ {unit_rate:,.4f} {dst}, date: {rate_date})"
            )
        except Exception as e:
            return f"Currency conversion failed ({from_currency} -> {to_currency}): {e}"


@mcp.tool()
def get_route_distance(origin: str, destination: str) -> str:
    """
    Calculate real driving distance (km) and estimated travel time between two places
    using OpenStreetMap (Nominatim + OSRM). Useful for grouping nearby attractions.
    """
    try:
        # Step 1: geocode both endpoints
        p1 = _geocode_place(origin)
        if not p1:
            return f"Could not locate origin: '{origin}'."

        p2 = _geocode_place(destination)
        if not p2:
            return f"Could not locate destination: '{destination}'."

        # Step 2: ask OSRM for the driving route between the two points
        coords = f"{p1['lon']},{p1['lat']};{p2['lon']},{p2['lat']}"
        route_resp = requests.get(
            f"https://router.project-osrm.org/route/v1/driving/{quote(coords, safe=',;')}",
            params={"overview": "false"},
            headers=HEADERS,
            timeout=12,
        )
        route_resp.raise_for_status()
        routes = route_resp.json().get("routes") or []
        if not routes:
            return f"No drivable route found between '{origin}' and '{destination}'."

        # Step 3: convert meters/seconds into km + "Xh Ym" string
        dist_km = routes[0]["distance"] / 1000.0
        dur_min = routes[0]["duration"] / 60.0
        hours, mins = divmod(int(round(dur_min)), 60)
        time_str = f"{hours}h {mins}m" if hours else f"{mins}m"

        return (
            f"Route: {origin} -> {destination}\n"
            f"- Distance: {dist_km:.1f} km\n"
            f"- Estimated driving time: {time_str}"
        )
    except Exception as e:
        return f"Route lookup failed ({origin} -> {destination}): {e}"


# ===========================================================================
# Entrypoint
# ===========================================================================

if __name__ == "__main__":
    mcp.run(transport="stdio")