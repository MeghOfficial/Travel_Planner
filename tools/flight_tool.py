import os
import re
import certifi
import airportsdata
import pycountry
import requests
from dotenv import load_dotenv

load_dotenv()

os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

API_KEY = os.getenv("AVIATIONSTACK_API_KEY")

DEFAULT_ORIGIN_IATA = os.getenv("DEFAULT_ORIGIN_IATA", "DEL")
BASE_URL = "https://api.aviationstack.com/v1/flights"

AIRPORTS = airportsdata.load("IATA")

COUNTRY_ALIASES = {
    "usa": "US",
    "u.s.a": "US",
    "u.s.": "US",
    "america": "US",
    "united states": "US",
    "uk": "GB",
    "u.k.": "GB",
    "britain": "GB",
    "england": "GB",
    "uae": "AE",
    "dubai": "AE",
    "south korea": "KR",
    "korea": "KR",
    "russia": "RU",
    "vietnam": "VN",
    "bangladesh": "BD",
    "india": "IN",
    "japan": "JP",
    "china": "CN",
    "singapore": "SG",
    "malaysia": "MY",
    "thailand": "TH",
    "indonesia": "ID",
    "nepal": "NP",
    "qatar": "QA",
    "saudi arabia": "SA",
    "turkey": "TR",
    "canada": "CA",
    "australia": "AU",
    "germany": "DE",
    "france": "FR",
    "italy": "IT",
    "spain": "ES",
}

COUNTRY_MAIN_AIRPORT = {
    "BD": "DAC",
    "IN": "DEL",
    "JP": "NRT",
    "US": "JFK",
    "GB": "LHR",
    "AE": "DXB",
    "SG": "SIN",
    "MY": "KUL",
    "TH": "BKK",
    "ID": "CGK",
    "CN": "PEK",
    "KR": "ICN",
    "NP": "KTM",
    "QA": "DOH",
    "SA": "JED",
    "TR": "IST",
    "CA": "YYZ",
    "AU": "SYD",
    "DE": "FRA",
    "FR": "CDG",
    "IT": "FCO",
    "ES": "MAD",
}

CITY_MAIN_AIRPORT = {
    "ahmedabad": "AMD",
    "dhaka": "DAC",
    "delhi": "DEL",
    "new delhi": "DEL",
    "mumbai": "BOM",
    "kolkata": "CCU",
    "chennai": "MAA",
    "bangalore": "BLR",
    "bengaluru": "BLR",
    "hyderabad": "HYD",
    "pune": "PNQ",
    "goa": "GOI",
    "jaipur": "JAI",
    "tokyo": "NRT",
    "osaka": "KIX",
    "kyoto": "KIX",
    "new york": "JFK",
    "london": "LHR",
    "dubai": "DXB",
    "singapore": "SIN",
    "kuala lumpur": "KUL",
    "bangkok": "BKK",
    "doha": "DOH",
    "istanbul": "IST",
    "toronto": "YYZ",
    "sydney": "SYD",
    "paris": "CDG",
    "rome": "FCO",
    "madrid": "MAD",
    "frankfurt": "FRA",
}


def clean_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    stop_words = [
        "flight", "flights", "ticket", "tickets", "trip", "travel",
        "plan", "complete", "days", "day", "including", "hotel",
        "hotels", "sightseeing", "under", "budget", "info", "information",
    ]
    words = [w for w in text.split() if w not in stop_words]
    return " ".join(words).strip()


def country_name_to_code(text: str):
    text = clean_text(text)

    if text in COUNTRY_ALIASES:
        return COUNTRY_ALIASES[text]

    try:
        country = pycountry.countries.lookup(text)
        return country.alpha_2
    except LookupError:
        pass

    for country in pycountry.countries:
        country_name = country.name.lower()
        if country_name in text:
            return country.alpha_2

    for alias, code in COUNTRY_ALIASES.items():
        if alias in text:
            return code

    return None


def airport_country_matches(airport: dict, country_code: str) -> bool:
    airport_country = str(airport.get("country", "")).upper().strip()

    if airport_country == country_code:
        return True

    try:
        country = pycountry.countries.get(alpha_2=country_code)
        if country and airport_country.lower() == country.name.lower():
            return True
    except Exception:
        pass

    return False


def get_best_airport_for_country(country_code: str):
    preferred = COUNTRY_MAIN_AIRPORT.get(country_code)

    if preferred and preferred in AIRPORTS:
        return preferred

    candidates = []
    for iata, airport in AIRPORTS.items():
        if not iata:
            continue

        if airport_country_matches(airport, country_code):
            name = str(airport.get("name", "")).lower()
            city = str(airport.get("city", "")).lower()

            score = 0
            if "international" in name:
                score += 50
            if "intl" in name:
                score += 40
            if "capital" in name:
                score += 20
            if city:
                score += 5

            candidates.append((score, iata))

    if not candidates:
        return None

    candidates.sort(reverse=True)
    return candidates[0][1]


def resolve_location_to_iata(location: str):
    if not location:
        return None

    raw_location = location.strip()

    if re.fullmatch(r"[A-Za-z]{3}", raw_location):
        code = raw_location.upper()
        if code in AIRPORTS:
            return code

    location_clean = clean_text(raw_location)
    if not location_clean:
        return None

    if location_clean in CITY_MAIN_AIRPORT:
        return CITY_MAIN_AIRPORT[location_clean]

    country_code = country_name_to_code(location_clean)
    if country_code:
        airport = get_best_airport_for_country(country_code)
        if airport:
            return airport

    city_matches = []
    for iata, airport in AIRPORTS.items():
        city = str(airport.get("city", "")).lower().strip()
        name = str(airport.get("name", "")).lower().strip()

        score = 0
        if city == location_clean:
            score += 100
        elif location_clean in city:
            score += 70

        if location_clean in name:
            score += 50
        if "international" in name:
            score += 10

        if score > 0:
            city_matches.append((score, iata))

    if city_matches:
        city_matches.sort(reverse=True)
        return city_matches[0][1]

    return None


def find_location_mentions(query: str):
    q = query.lower()
    mentions = []

    for alias in COUNTRY_ALIASES:
        if re.search(rf"\b{re.escape(alias)}\b", q):
            mentions.append(alias)

    for country in pycountry.countries:
        name = country.name.lower()
        if len(name) >= 4 and re.search(rf"\b{re.escape(name)}\b", q):
            mentions.append(name)

    for city in CITY_MAIN_AIRPORT:
        if re.search(rf"\b{re.escape(city)}\b", q):
            mentions.append(city)

    unique_mentions = []
    for item in mentions:
        if item not in unique_mentions:
            unique_mentions.append(item)

    return unique_mentions


def parse_route(query: str, default_origin_iata: str | None = None):
    fallback_origin = (default_origin_iata or DEFAULT_ORIGIN_IATA).upper()
    q = query.strip()
    q_lower = q.lower()

    global_keywords = [
        "all country",
        "all countries",
        "global flight",
        "global flights",
        "all flight",
        "all flights",
        "worldwide flight",
        "worldwide flights",
    ]
    if any(keyword in q_lower for keyword in global_keywords):
        return None, None

    codes = re.findall(r"\b[A-Z]{3}\b", q)
    if len(codes) >= 2:
        return codes[0].upper(), codes[1].upper()

    match = re.search(
        r"\bfrom\s+(.+?)\s+\bto\s+(.+?)(?:\s+(?:on|for|under|including|with|in|at)\b|[.!?]|$)",
        q_lower,
    )
    if match:
        return (
            resolve_location_to_iata(match.group(1)),
            resolve_location_to_iata(match.group(2)),
        )

    match = re.search(
        r"\bto\s+(.+?)\s+\bfrom\s+(.+?)(?:\s+(?:on|for|under|including|with|in|at)\b|[.!?]|$)",
        q_lower,
    )
    if match:
        return (
            resolve_location_to_iata(match.group(2)),
            resolve_location_to_iata(match.group(1)),
        )

    match = re.search(r"\bfrom\s+(.+?)(?:[.!?]|$)", q_lower)
    if match:
        return resolve_location_to_iata(match.group(1)), None

    match = re.search(r"\bto\s+(.+?)(?:[.!?]|$)", q_lower)
    if match:
        return None, resolve_location_to_iata(match.group(1))

    mentions = find_location_mentions(q)
    if len(mentions) >= 2:
        return (
            resolve_location_to_iata(mentions[0]),
            resolve_location_to_iata(mentions[1]),
        )

    if len(mentions) == 1:
        return fallback_origin, resolve_location_to_iata(mentions[0])

    return None, None


def format_flight(flight: dict) -> str:
    airline = (flight.get("airline") or {}).get("name") or "Unknown airline"
    flight_number = (flight.get("flight") or {}).get("iata") or "Unknown flight number"
    status = flight.get("flight_status") or "Unknown"

    dep = flight.get("departure") or {}
    arr = flight.get("arrival") or {}

    dep_delay = dep.get("delay")
    arr_delay = arr.get("delay")

    return f"""
    Airline: {airline}
    Flight: {flight_number}
    Status: {status}

    Departure:
    - Airport: {dep.get("airport") or "Unknown departure airport"}
    - IATA: {dep.get("iata") or "Unknown"}
    - Terminal: {dep.get("terminal") or "N/A"}
    - Gate: {dep.get("gate") or "N/A"}
    - Scheduled: {dep.get("scheduled") or "Unknown"}
    - Delay: {f"{dep_delay} minutes" if dep_delay is not None else "N/A"}

    Arrival:
    - Airport: {arr.get("airport") or "Unknown arrival airport"}
    - IATA: {arr.get("iata") or "Unknown"}
    - Terminal: {arr.get("terminal") or "N/A"}
    - Gate: {arr.get("gate") or "N/A"}
    - Scheduled: {arr.get("scheduled") or "Unknown"}
    - Delay: {f"{arr_delay} minutes" if arr_delay is not None else "N/A"}
    """.strip()


def search_flights(
        query: str,
        limit: int = 5,
        default_origin_iata: str | None = None,
    ) -> str:
        if not API_KEY:
            return (
                "Flight API error: AVIATIONSTACK_API_KEY is missing.\n"
                "Please add AVIATIONSTACK_API_KEY to your .env file."
            )

        dep_iata, arr_iata = parse_route(query, default_origin_iata=default_origin_iata)

        params = {
            "access_key": API_KEY,
            "limit": min(limit, 100),
        }
        if dep_iata:
            params["dep_iata"] = dep_iata
        if arr_iata:
            params["arr_iata"] = arr_iata

        try:
            response = requests.get(BASE_URL, params=params, timeout=30)
            data = response.json()
        except requests.exceptions.RequestException as e:
            return f"Flight API request failed: {e}"
        except ValueError:
            return "Flight API returned invalid JSON."

        if "error" in data:
            error = data["error"]
            return (
                "Flight API error:\n"
                f"Code: {error.get('code', 'Unknown')}\n"
                f"Message: {error.get('message', 'Unknown error')}"
            )

        flight_data = data.get("data", [])
        if not flight_data:
            route_text = ""
            if dep_iata and arr_iata:
                route_text = f" for route {dep_iata} to {arr_iata}"
            elif dep_iata:
                route_text = f" from {dep_iata}"
            elif arr_iata:
                route_text = f" to {arr_iata}"

            return (
                f"No live flight data found{route_text}.\n\n"
                "Note: AviationStack provides live/status flight data, not ticket prices."
            )

        if dep_iata and arr_iata:
            route_info = f"Live flights from {dep_iata} to {arr_iata}"
        elif dep_iata:
            route_info = f"Live flights from {dep_iata}"
        elif arr_iata:
            route_info = f"Live flights to {arr_iata}"
        else:
            route_info = "Global live flights"

        formatted_flights = [format_flight(flight) for flight in flight_data[:limit]]
        return f"{route_info}\n\n" + "\n\n---\n\n".join(formatted_flights)


if __name__ == "__main__":
    print(search_flights("Plan a 5 days Dubai trip from Ahmedabad", limit=3))