"""
feasibility.py
--------------
Deterministic Evaluator-Optimizer that checks a generated travel plan against
user constraints: INR budget caps and rain-vs-outdoor-activity conflicts.
Performs zero LLM calls and returns structured feedback for targeted re-planning.
"""

import re
from typing import Optional

# Approximate static FX fallbacks to INR (used only when user states a non-INR budget)
STATIC_FX_TO_INR = {
    "INR": 1.0,
    "RS": 1.0,
    "USD": 85.0,
    "EUR": 92.0,
    "GBP": 108.0,
    "AED": 23.2,
    "SGD": 63.5,
    "THB": 2.5,
    "AUD": 55.0,
    "CAD": 61.0,
    "JPY": 0.56,
}

# Tolerance buffer so minor rounding (e.g., ₹76,000 vs ₹75,000) does not trigger a wasted retry
BUDGET_TOLERANCE_RATIO = 1.03

# Rain probability threshold (%) that flags outdoor-heavy activities
RAIN_RISK_THRESHOLD = 65

# Keywords that suggest exposed outdoor activities (rain-sensitive)
OUTDOOR_KEYWORDS = (
    "beach",
    "desert safari",
    "safari",
    "trek",
    "hike",
    "hiking",
    "waterpark",
    "water park",
    "theme park",
    "boat",
    "cruise",
    "snorkel",
    "scuba",
    "kayak",
    "paragliding",
    "zipline",
    "cycling",
    "picnic",
    "open-air",
    "rooftop",
)

# Cues that indicate the itinerary already includes an indoor fallback
INDOOR_MITIGATION_CUES = (
    "indoor",
    "backup",
    "if it rains",
    "rain alternative",
    "weather permitting",
    "mall",
    "museum",
)


# =========================
# Numeric Parsing Helpers
# =========================

def _scale_number(raw_num: str, suffix: str = "") -> Optional[float]:
    """Convert '80,000', '80k', or '1.5 lakh' into a numeric float."""
    try:
        val = float(raw_num.replace(",", "").strip())
    except ValueError:
        return None
    suf = (suffix or "").strip().lower()
    if suf == "k":
        val *= 1_000
    elif suf in ("l", "lac", "lacs", "lakh", "lakhs"):
        val *= 100_000
    return val


def parse_budget_to_inr(budget_text: str) -> Optional[int]:
    """
    Deterministically extract a numeric budget in INR from strings like:
    '75000 INR', '₹80,000', 'under 75k', '1.2 lakh', '$1000', 'AED 3000'.
    """
    text = (budget_text or "").strip()
    if not text:
        return None

    # 1) Explicit currency symbol or ISO code before number (e.g., ₹75,000, $1,000, USD 900, Rs. 50k)
    prefix_match = re.search(
        r"(₹|\$|€|£|\b(?:INR|RS\.?|USD|EUR|GBP|AED|SGD|THB|AUD|CAD|JPY)\b)\s*(\d[\d,]*(?:\.\d+)?)\s*(k|lakhs?|lacs?|l\b)?",
        text,
        flags=re.IGNORECASE,
    )
    if prefix_match:
        sym, num_str, suffix = prefix_match.groups()
        val = _scale_number(num_str, suffix or "")
        if val and val > 0:
            sym_clean = sym.upper().replace(".", "")
            currency = {"$": "USD", "€": "EUR", "£": "GBP", "₹": "INR"}.get(sym_clean, sym_clean)
            return int(round(val * STATIC_FX_TO_INR.get(currency, 1.0)))

    # 2) Number followed by currency or scale (e.g., 75000 INR, 80k, 1.5 lakh, 1000 USD)
    suffix_match = re.search(
        r"(\d[\d,]*(?:\.\d+)?)\s*(k|lakhs?|lacs?)?\s*(INR|RS\.?|USD|EUR|GBP|AED|SGD|THB|AUD|CAD|JPY|rupees?)?\b",
        text,
        flags=re.IGNORECASE,
    )
    if suffix_match:
        num_str, scale, cur = suffix_match.groups()
        val = _scale_number(num_str, scale or "")
        if val and val >= 500:  # Ignore day counts like "4 days"
            cur_clean = (cur or "INR").upper().replace(".", "")
            if cur_clean.startswith("RUPEE"):
                cur_clean = "INR"
            return int(round(val * STATIC_FX_TO_INR.get(cur_clean, 1.0)))

    return None


def _extract_tagged_int(text: str, tag: str) -> Optional[int]:
    """Extract a numeric value following a `TAG:` marker (with optional currency/scale)."""
    match = re.search(
        rf"{tag}\s*:\s*(?:₹|INR|Rs\.?)?\s*(\d[\d,]*(?:\.\d+)?)\s*(k|lakhs?|lacs?)?",
        text or "",
        flags=re.IGNORECASE,
    )
    if not match:
        return None
    val = _scale_number(match.group(1), match.group(2) or "")
    return int(round(val)) if val and val > 0 else None


def parse_estimated_total_inr(budget_analysis: str) -> Optional[int]:
    """Read the structured tag from budget_agent first, with regex fallbacks for Markdown totals."""
    text = budget_analysis or ""
    if not text.strip():
        return None

    # Primary: exact deterministic tag requested in budget_agent prompt
    tagged = _extract_tagged_int(text, "ESTIMATED_TOTAL_INR")
    if tagged:
        return tagged

    # Fallback: look for a line mentioning "total" with an INR amount (handle ranges by taking upper or single value)
    for line in reversed(text.splitlines()):
        if not re.search(r"\b(grand\s+total|estimated\s+total|total\s+cost|total\s+estimated|total)\b", line, re.IGNORECASE):
            continue
        amounts = re.findall(
            r"(?:₹|\bINR\b|\bRs\.?)\s*(\d[\d,]*(?:\.\d+)?)\s*(k|lakhs?|lacs?)?",
            line,
            flags=re.IGNORECASE,
        )
        parsed = [_scale_number(n, s) for n, s in amounts]
        parsed = [int(round(v)) for v in parsed if v and v >= 1000]
        if parsed:
            # If a range like ₹65,000 - ₹78,000 is given, check the lower bound to avoid false alarms
            return min(parsed)

    return None


def parse_flight_cost_inr(budget_analysis: str) -> Optional[int]:
    """Read the FLIGHT_COST_INR tag from a budget_agent response."""
    return _extract_tagged_int(budget_analysis or "", "FLIGHT_COST_INR")


# =========================
# Weather Conflict Detection
# =========================

def find_rainy_outdoor_conflicts(weather_results: str, itinerary_plan: str) -> list[str]:
    """
    Pure-Python weather feasibility check:
    Finds days with >= RAIN_RISK_THRESHOLD% rain chance (or storm/heavy rain)
    and verifies the itinerary did not schedule exposed outdoor activities without indoor backup.
    """
    if not weather_results or not itinerary_plan:
        return []

    # 1) Identify rainy day numbers from Open-Meteo daily forecast lines
    forecast_lines = [
        ln.strip()
        for ln in weather_results.splitlines()
        if re.search(r"\b20\d{2}-\d{2}-\d{2}\b|\bday\s*\d+\b", ln, re.IGNORECASE)
    ]
    rainy_days: dict[int, str] = {}
    for idx, line in enumerate(forecast_lines, start=1):
        pct_matches = re.findall(r"(\d{1,3})\s*%", line)
        max_pct = max((int(p) for p in pct_matches if int(p) <= 100), default=0)
        severe_word = bool(re.search(r"\b(heavy\s+rain|thunderstorm|downpour|storm)\b", line, re.IGNORECASE))
        if max_pct >= RAIN_RISK_THRESHOLD or severe_word:
            reason = f"{max_pct}% rain" if max_pct >= RAIN_RISK_THRESHOLD else "heavy rain/storm"
            rainy_days[idx] = reason

    if not rainy_days:
        return []

    # 2) Split itinerary by Day N sections and scan for exposed outdoor activities
    sections = re.split(r"(?im)^\s*(?:#{1,4}\s*|\*{1,2})?day\s+(\d+)\b", itinerary_plan)
    # sections format: [preamble, '1', day1_text, '2', day2_text, ...]
    conflicts: list[str] = []
    for i in range(1, len(sections) - 1, 2):
        try:
            day_num = int(sections[i])
        except ValueError:
            continue
        if day_num not in rainy_days:
            continue

        day_body = sections[i + 1].lower()

        # Skip if the day already mentions an indoor fallback / mitigation
        if any(cue in day_body for cue in INDOOR_MITIGATION_CUES):
            continue

        # Flag if any outdoor keyword appears without a backup plan
        hit_activities = [kw for kw in OUTDOOR_KEYWORDS if kw in day_body]
        if hit_activities:
            sample = ", ".join(hit_activities[:2])
            conflicts.append(
                f"Day {day_num} has high rain risk ({rainy_days[day_num]}), "
                f"but schedules outdoor activity ({sample}). Move it to a drier day or swap to indoor spots."
            )

    return conflicts


# =========================
# Public Entrypoint: Full Feasibility Check
# =========================

def evaluate_plan_feasibility(
    constraints: dict,
    user_query: str,
    budget_analysis: str,
    weather_results: str,
    itinerary_plan: str,
) -> dict:
    """
    100% deterministic Evaluator–Optimizer check (0 LLM calls).
    Returns:
      {
        "passed": bool,
        "targets": list[str],      # subset of ["hotel_agent", "itinerary_agent"]
        "feedback": str,           # concrete numeric/day fix instruction
        "summary": str,            # short status message for SSE / trace
      }
    """
    issues: list[str] = []
    targets: list[str] = []

    # --- Check 1: Budget Cap ---
    raw_budget = str((constraints or {}).get("budget") or "")
    user_budget_inr = parse_budget_to_inr(raw_budget)

    # Fallback scan if Supervisor omitted budget from trip_constraints
    if user_budget_inr is None:
        q_match = re.search(
            r"(?:under|below|within|max|budget(?:\s+of)?)\s+([^\.,;\n]{2,24})",
            user_query or "",
            flags=re.IGNORECASE,
        )
        if q_match:
            user_budget_inr = parse_budget_to_inr(q_match.group(1))

    # Compare estimated total against user cap (with tolerance)
    est_total_inr = parse_estimated_total_inr(budget_analysis)
    if user_budget_inr and est_total_inr and est_total_inr > int(user_budget_inr * BUDGET_TOLERANCE_RATIO):
        overshoot = est_total_inr - user_budget_inr
        duration_days = (constraints or {}).get("duration_days") or 3
        nights = max(1, int(duration_days) - 1) if int(duration_days) > 1 else 1
        flight_inr = parse_flight_cost_inr(budget_analysis)

        # Tailor the feedback message based on how much flights eat into the budget
        if flight_inr and flight_inr < user_budget_inr:
            remaining = user_budget_inr - flight_inr
            max_hotel_night = max(1200, int((remaining * 0.45) / nights))
            issues.append(
                f"BUDGET OVERRUN: Estimated total is ₹{est_total_inr:,}, exceeding the user's ₹{user_budget_inr:,} cap by ₹{overshoot:,}. "
                f"Flights already take ~₹{flight_inr:,}. Search budget hotels strictly under ₹{max_hotel_night:,}/night "
                f"and replace pricey paid attractions with free/low-cost sights."
            )
        elif flight_inr and flight_inr >= user_budget_inr:
            issues.append(
                f"BUDGET OVERRUN: Estimated total is ₹{est_total_inr:,} vs ₹{user_budget_inr:,} cap (flights alone are ~₹{flight_inr:,}). "
                f"Find the cheapest well-rated budget stays/hostels and free activities, and note the tight flight-cost constraint clearly."
            )
        else:
            issues.append(
                f"BUDGET OVERRUN: Estimated total is ₹{est_total_inr:,}, exceeding the user's ₹{user_budget_inr:,} cap by ₹{overshoot:,}. "
                f"Find cheaper hotel options to cut at least ₹{overshoot:,} and swap expensive paid activities for free/budget alternatives."
            )

        targets.extend(["hotel_agent", "itinerary_agent"])

    # --- Check 2: Weather vs. Outdoor Itinerary ---
    weather_conflicts = find_rainy_outdoor_conflicts(weather_results, itinerary_plan)
    if weather_conflicts:
        issues.extend(weather_conflicts)
        if "itinerary_agent" not in targets:
            targets.append("itinerary_agent")

    # --- Result: pass or return targeted feedback ---
    if not issues:
        budget_note = (
            f"₹{est_total_inr:,} <= ₹{user_budget_inr:,}"
            if (user_budget_inr and est_total_inr)
            else "constraints ok"
        )
        return {
            "passed": True,
            "targets": [],
            "feedback": "",
            "summary": f"Feasibility Critic passed ({budget_note}, 0 LLM calls)",
        }

    return {
        "passed": False,
        "targets": targets,
        "feedback": "\n".join(f"- {item}" for item in issues),
        "summary": f"Feasibility Critic triggered re-optimization ({len(issues)} issue{'s' if len(issues) > 1 else ''})",
    }