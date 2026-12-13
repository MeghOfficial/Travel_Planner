"""
agents/weather_agent.py
-----------------------
Single Responsibility (Wave 1): Fetch the multi-day weather forecast from
our local Open-Meteo MCP server (`travel_utils`). Skips extra LLM summary
because Open-Meteo already returns clean bullet text.
"""

import datetime
import sys

from agents.llm_config import fast_llm
from agents.state import TravelState
from agents.utils import format_constraints, run_mcp_agent
from mcp_client import get_server_tools

# Only the weather forecast tool is allowed here (Layer 2 Action Guardrail)
WEATHER_ALLOWED_TOOLS = {"travel_utils_get_weather_forecast"}


def weather_agent(state: TravelState) -> dict:
    """Fetch destination weather forecast (temperature, rain chance, conditions)."""
    today = datetime.date.today()

    # --- Pull the resolved query + trip constraints from shared state ------
    query = state.get("resolved_query") or state["user_query"]
    constraints = state.get("trip_constraints") or {}

    # Load only the weather MCP tool; skip the wave gracefully if it fails
    try:
        weather_tools = get_server_tools(
            "travel_utils", allow_names=WEATHER_ALLOWED_TOOLS
        )
    except Exception as exc:
        print(f"[Weather Agent] Failed to load MCP tool: {exc}", file=sys.stderr)
        weather_tools = []

    # --- Prompt the LLM to extract the city and call the forecast tool -----
    system_prompt = (
        f"Today is {today.isoformat()}. Extract the destination city and call "
        "`travel_utils_get_weather_forecast` (default 5 days, max 16)."
    )

    # Run the shared MCP worker; skip summarization because Open-Meteo
    # already returns clean, structured bullet text (saves 1 LLM call)
    text, calls = run_mcp_agent(
        system_prompt=system_prompt,
        user_prompt=f"Weather for: {query}\nConstraints:\n{format_constraints(constraints)}",
        tools=weather_tools,
        allowed_names=WEATHER_ALLOWED_TOOLS,
        llm=fast_llm,
        summarize=False,  # Open-Meteo output is already clean, structured text (saves 1 LLM call)
        label="weather_agent",
    )

    # --- Persist the forecast back into shared state ----------------------
    return {
        "weather_results": (text or "Weather forecast unavailable.")[:1500],
        "llm_calls": calls,
        "agent_trace": ["weather_agent"],
    }