"""
calendar_export.py
------------------
Converts a Markdown travel plan into a structured TripSchedule (via LLM)
and exports it as Google Maps links and an RFC-5545 .ics calendar file.
Handles stop grouping by day, deterministic map URLs, and ICS escaping/folding.
"""

import datetime
import re
import uuid
from collections import defaultdict
from typing import Optional
from urllib.parse import quote_plus

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field


# =========================
# Pydantic Structured Output Schemas
# =========================

class TripStop(BaseModel):
    """A single scheduled stop (activity, flight, hotel, or meal) in the itinerary."""

    day_number: int = Field(
        ge=1,
        description="1-indexed day number of the trip (e.g., 1, 2, 3).",
    )
    date_iso: Optional[str] = Field(
        default=None,
        description="Exact date in YYYY-MM-DD format if explicitly stated; otherwise null.",
    )
    start_time: str = Field(
        default="09:00",
        description="24-hour start time HH:MM (e.g., 09:00, 14:30, 19:00).",
    )
    end_time: str = Field(
        default="11:00",
        description="24-hour end time HH:MM after start_time (e.g., 11:00, 16:30, 21:00).",
    )
    title: str = Field(
        description="Short activity title (e.g., 'Visit Burj Khalifa', 'Lunch at Saravanaa Bhavan')."
    )
    place_name: str = Field(
        description="Clean searchable landmark, hotel, restaurant, or airport name for Google Maps."
    )
    notes: str = Field(
        default="",
        description="Brief practical note (ticket tip, meal type, transit cue).",
    )


class TripSchedule(BaseModel):
    """Full itinerary: trip metadata plus chronologically ordered stops."""

    trip_title: str = Field(description="Clean short title for the trip calendar.")
    destination_city: str = Field(
        description="Primary destination city and country (e.g., 'Dubai, UAE')."
    )
    start_date: Optional[str] = Field(
        default=None,
        description="Trip start date in YYYY-MM-DD if stated; otherwise null.",
    )
    stops: list[TripStop] = Field(
        default_factory=list,
        description="Ordered chronological list of itinerary stops, flights, hotel check-ins, sightseeing, and meals.",
    )


# =========================
# Agentic Structured Extraction
# =========================

def extract_trip_schedule(llm, itinerary_markdown: str, trip_title: str = "Trip Plan") -> TripSchedule:
    """Use Gemini structured output to convert a Markdown travel plan into a validated TripSchedule."""
    today = datetime.date.today()
    extractor = llm.with_structured_output(TripSchedule)

    # Ask the LLM for a strict structured schedule, with explicit formatting rules
    schedule = extractor.invoke(
        [
            SystemMessage(
                content=(
                    f"You convert travel itineraries into a clean structured schedule. Today is {today.isoformat()}.\n"
                    "RULES:\n"
                    "- Extract every concrete day-by-day stop (attractions, hotels, restaurants, flights/transfers) in chronological order.\n"
                    "- Assign realistic non-overlapping 24-hour HH:MM start_time and end_time values "
                    "(Morning ~09:00-12:00, Lunch ~12:30-14:00, Afternoon ~14:30-17:30, Evening ~18:30-21:00).\n"
                    "- Keep `place_name` clean and directly searchable on Google Maps (no bullet symbols or prices).\n"
                    "- If the text contains NO itinerary or schedule stops (e.g. only weather or a refusal), return an empty `stops` list."
                )
            ),
            HumanMessage(
                content=f"Trip Title: {trip_title}\n\nTravel Plan:\n{itinerary_markdown[:12000]}"
            ),
        ]
    )

    # Fall back to an empty schedule if the model returns nothing
    if not schedule:
        return TripSchedule(trip_title=trip_title, destination_city="", stops=[])
    return schedule


# =========================
# Deterministic Google Maps URL Builders
# =========================

def build_google_maps_pin_url(place_name: str, city: str = "") -> str:
    """Build a Google Maps search URL for a single place pin."""
    query = f"{place_name}, {city}".strip(", ") if city and city.lower() not in place_name.lower() else place_name
    return f"https://www.google.com/maps/search/?api=1&query={quote_plus(query)}"


def build_google_maps_day_route_url(places: list[str], city: str = "") -> str:
    """Build a deterministic Google Maps multi-stop directions URL for a single day."""
    # Clean places and drop duplicates while preserving order
    cleaned = []
    for p in places:
        q = f"{p}, {city}".strip(", ") if city and city.lower() not in p.lower() else p
        if q and q not in cleaned:
            cleaned.append(q)

    # Empty / single-place cases don't need a directions link
    if not cleaned:
        return ""
    if len(cleaned) == 1:
        return f"https://www.google.com/maps/search/?api=1&query={quote_plus(cleaned[0])}"

    origin = quote_plus(cleaned[0])
    destination = quote_plus(cleaned[-1])

    # Two stops = simple origin→destination directions
    if len(cleaned) == 2:
        return f"https://www.google.com/maps/dir/?api=1&origin={origin}&destination={destination}&travelmode=driving"

    # Google Maps supports up to 9 waypoints cleanly in URL links
    waypoints = "|".join(quote_plus(w) for w in cleaned[1:-1][:8])
    return (
        f"https://www.google.com/maps/dir/?api=1"
        f"&origin={origin}&destination={destination}&waypoints={waypoints}&travelmode=driving"
    )


def build_map_routes_payload(schedule: TripSchedule) -> dict:
    """Group stops by day with deterministic Google Maps pin links + daily route URL."""
    # Bucket all stops by their day number
    grouped: dict[int, list[TripStop]] = defaultdict(list)
    for stop in schedule.stops:
        grouped[stop.day_number].append(stop)

    # Build one entry per day with a route URL and per-stop pin URLs
    days_out = []
    for day_num in sorted(grouped.keys()):
        day_stops = grouped[day_num]
        place_names = [s.place_name for s in day_stops if s.place_name.strip()]
        days_out.append(
            {
                "day": day_num,
                "date": day_stops[0].date_iso,
                "route_url": build_google_maps_day_route_url(place_names, schedule.destination_city),
                "stops": [
                    {
                        "time": f"{s.start_time}–{s.end_time}",
                        "title": s.title,
                        "place": s.place_name,
                        "maps_url": build_google_maps_pin_url(s.place_name, schedule.destination_city),
                    }
                    for s in day_stops
                ],
            }
        )

    return {
        "trip_title": schedule.trip_title,
        "destination": schedule.destination_city,
        "days": days_out,
    }


# =========================
# Deterministic RFC-5545 (.ics) Calendar Builder
# =========================

def _parse_iso_date(date_str: Optional[str]) -> Optional[datetime.date]:
    """Parse a YYYY-MM-DD prefix into a date, or return None on failure."""
    if not date_str:
        return None
    try:
        return datetime.date.fromisoformat(date_str.strip()[:10])
    except ValueError:
        return None


def _parse_hhmm(time_str: str, fallback: tuple[int, int]) -> tuple[int, int]:
    """Parse an HH:MM string into (hour, minute), or return the fallback."""
    match = re.match(r"^(\d{1,2}):(\d{2})$", (time_str or "").strip())
    if not match:
        return fallback
    hour, minute = int(match.group(1)), int(match.group(2))
    if 0 <= hour <= 23 and 0 <= minute <= 59:
        return hour, minute
    return fallback


def _ics_escape(value: str) -> str:
    """Escape special characters per RFC-5545 (backslash, comma, semicolon, newline)."""
    text = (value or "").replace("\\", "\\\\")
    text = text.replace(";", r"\;").replace(",", r"\,")
    text = text.replace("\r\n", r"\n").replace("\n", r"\n")
    return text


def _fold_ics_line(line: str, limit: int = 75) -> str:
    """Fold long lines per RFC-5545 (75-char safe chunks)."""
    if len(line) <= limit:
        return line
    chunks = [line[:limit]]
    idx = limit
    while idx < len(line):
        chunks.append(" " + line[idx : idx + limit - 1])
        idx += limit - 1
    return "\r\n".join(chunks)


def build_ics_file(schedule: TripSchedule) -> str:
    """
    Generate a standards-compliant .ics file importable into Google Calendar,
    Apple Calendar, and Outlook. Uses floating local times so itinerary hours
    stay accurate at the destination regardless of the user's current timezone.
    """
    # Anchor the calendar to a start date (explicit, else +14 days from today)
    base_date = (
        _parse_iso_date(schedule.start_date)
        or (datetime.date.today() + datetime.timedelta(days=14))
    )
    dtstamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    # Calendar header
    lines = [
        "BEGIN:VCALENDAR",
        "VERSION:2.0",
        "PRODID:-//TripMate AI//Travel Itinerary Exporter//EN",
        "CALSCALE:GREGORIAN",
        "METHOD:PUBLISH",
        _fold_ics_line(f"X-WR-CALNAME:{_ics_escape(schedule.trip_title)}"),
    ]

    # Emit one VEVENT per stop
    for stop in schedule.stops:
        event_date = _parse_iso_date(stop.date_iso) or (
            base_date + datetime.timedelta(days=max(0, stop.day_number - 1))
        )
        sh, sm = _parse_hhmm(stop.start_time, (9, 0))
        eh, em = _parse_hhmm(stop.end_time, (min(sh + 2, 23), sm))

        start_dt = datetime.datetime(event_date.year, event_date.month, event_date.day, sh, sm)
        end_dt = datetime.datetime(event_date.year, event_date.month, event_date.day, eh, em)
        # Guard against zero/negative durations
        if end_dt <= start_dt:
            end_dt = start_dt + datetime.timedelta(hours=1, minutes=30)

        maps_url = build_google_maps_pin_url(stop.place_name, schedule.destination_city)
        location = (
            f"{stop.place_name}, {schedule.destination_city}".strip(", ")
            if schedule.destination_city
            else stop.place_name
        )
        desc_parts = [f"Day {stop.day_number}"]
        if stop.notes:
            desc_parts.append(stop.notes)
        desc_parts.append(f"Google Maps: {maps_url}")

        lines.extend(
            [
                "BEGIN:VEVENT",
                f"UID:{uuid.uuid4().hex}@tripmate.ai",
                f"DTSTAMP:{dtstamp}",
                f"DTSTART:{start_dt.strftime('%Y%m%dT%H%M%S')}",
                f"DTEND:{end_dt.strftime('%Y%m%dT%H%M%S')}",
                _fold_ics_line(f"SUMMARY:{_ics_escape(f'Day {stop.day_number}: {stop.title}')}"),
                _fold_ics_line(f"LOCATION:{_ics_escape(location)}"),
                _fold_ics_line(f"DESCRIPTION:{_ics_escape(' | '.join(desc_parts))}"),
                _fold_ics_line(f"URL:{maps_url}"),
                "END:VEVENT",
            ]
        )

    lines.append("END:VCALENDAR")
    return "\r\n".join(lines) + "\r\n"