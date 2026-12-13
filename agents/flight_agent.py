"""
agents/flight_agent.py
----------------------
Single Responsibility (Wave 1): Find live flight options and flight status
using Kiwi + AviationStack MCP tools, with a safe local fallback if the
remote flight MCP server is unavailable.
"""

import datetime
import sys

from agents.llm_config import fast_llm
from agents.state import TravelState
from agents.utils import format_bullets, format_constraints, run_mcp_agent
from mcp_client import get_server_tools
from retry_utils import retry_call
from tools.flight_tool import search_flights as fallback_search_flights

# Only these two MCP tools are allowed inside this specialist (Layer 2 Action Guardrail)
FLIGHT_ALLOWED_TOOLS = {
    "kiwi_search-flight",
    "aviationstack_get_flight_status",
}


def flight_agent(state: TravelState) -> dict:
    """Search real flight options (prices, duration, stops, booking links) for the trip."""
    # --- Default departure date: two weeks from today ---------------------
    today = datetime.date.today()
    default_depart = (today + datetime.timedelta(days=14)).strftime("%d/%m/%Y")

    # --- Pull query + constraints + user profile from state ---------------
    query = state.get("resolved_query") or state["user_query"]
    constraints = state.get("trip_constraints") or {}
    semantic_block = format_bullets(state.get("semantic_memories") or state.get("ltm_memories", []))

    # Priority for departure airport: explicit trip constraint -> remembered home airport -> AMD
    home_airport = (
        constraints.get("origin_iata")
        or state.get("inferred_home_airport")
        or "AMD"
    )

    # Load only flight-related MCP tools; never crash the whole wave if a server is down
    try:
        flight_tools = get_server_tools(
            "kiwi", "aviationstack", allow_names=FLIGHT_ALLOWED_TOOLS
        )
    except Exception as exc:
        print(f"[Flight Agent] Failed to load MCP tools: {exc}", file=sys.stderr)
        flight_tools = []

    # --- Prompt the LLM with flight-specific instructions -----------------
    system_prompt = (
        f"You are the Flight Specialist Agent. Today is {today.isoformat()}.\n"
        f"Call `kiwi_search-flight` (default origin: {home_airport}, default departure: {default_depart}) "
        "to find 3-4 real flight options with prices, duration, stops, and booking links. "
        "Only call `aviationstack_get_flight_status` if the user asks for live status of a specific flight."
    )

    user_prompt = (
        f"Find flights for: {query}\n"
        f"Constraints:\n{format_constraints(constraints)}\n"
        f"User Travel Profile (Semantic Memory):\n{semantic_block}"
    )

    # --- Primary path: LLM + MCP tools ------------------------------------
    text, calls = run_mcp_agent(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        tools=flight_tools,
        allowed_names=FLIGHT_ALLOWED_TOOLS,
        llm=fast_llm,
        label="flight_agent",
    )

    # --- Fallback: local search if MCP returned nothing or failed ---------
    if not text:
        try:
            text = retry_call(
                fallback_search_flights,
                query,
                limit=4,
                default_origin_iata=home_airport,
                retries=1,
                label="flight_agent:fallback",
            )
        except Exception as exc:
            print(f"[Flight Agent] Fallback search failed: {exc}", file=sys.stderr)
            text = "Live flight search is temporarily unavailable. Please verify current fares on Kiwi or Google Flights."

    # --- Persist results back into shared state ---------------------------
    return {
        "flight_results": (text or "")[:2800],
        "llm_calls": calls,
        "agent_trace": ["flight_agent"],
    }