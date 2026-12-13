"""
agents/itinerary_agent.py
-------------------------
Single Responsibility (Wave 2 + Critic Re-Optimization): Build a realistic,
weather-aware day-by-day itinerary using route-distance and local dining/attraction
MCP tools, strictly following the user's Procedural Rules and Critic feedback.
"""

import sys

from langchain_core.messages import HumanMessage, SystemMessage

from agents.llm_config import fast_llm
from agents.state import TravelState
from agents.utils import (
    build_stm_context,
    extract_text,
    format_bullets,
    format_constraints,
    format_critic_fix,
    format_procedural_rules,
    run_mcp_agent,
)
from mcp_client import get_server_tools
from retry_utils import retry_call

# Only route timing and local web search are allowed here (Layer 2 Guardrail)
ITINERARY_ALLOWED_TOOLS = {
    "travel_utils_get_route_distance",
    "tavily_tavily_search",
}


def itinerary_agent(state: TravelState) -> dict:
    """Create or refine a day-by-day schedule based on weather, location, and preferences."""
    # --- Gather all memory/context blocks used in the prompt ---------------
    stm_context = build_stm_context(state, exclude_latest=True, max_tokens=1000)
    semantic_block = format_bullets(state.get("semantic_memories") or state.get("ltm_memories", []))
    episodic_block = format_bullets(state.get("episodic_memories", []))
    procedural_block = format_procedural_rules(state.get("procedural_rules", []))
    constraints = state.get("trip_constraints") or {}
    fix_block = format_critic_fix(state)

    # Load only itinerary-related MCP tools; fall back cleanly if a server is down
    try:
        itinerary_tools = get_server_tools(
            "travel_utils", "tavily", allow_names=ITINERARY_ALLOWED_TOOLS
        )
    except Exception as exc:
        print(f"[Itinerary Agent] Failed to load MCP tools: {exc}", file=sys.stderr)
        itinerary_tools = []

    # --- System prompt: planner role + weather-aware rules -----------------
    system_prompt = (
        "You are the Travel Itinerary Specialist Agent.\n"
        "Optionally call `travel_utils_get_route_distance` to verify travel times between major stops "
        "or `tavily_tavily_search` to check attraction timings and diet-matched dining (e.g., vegetarian restaurants), "
        "then build a realistic, weather-aware day-by-day draft itinerary.\n"
        "If rain risk is high on a specific day, prefer indoor attractions or explicitly include an indoor rain backup."
        + procedural_block
    )

    # --- User prompt: request + constraints + prior wave research ----------
    user_prompt = (
        f"User Request: {state['user_query']}\n"
        f"Resolved Context: {state.get('resolved_query') or state['user_query']}\n"
        f"Constraints:\n{format_constraints(constraints)}\n"
        f"User Travel Profile (Semantic Memory):\n{semantic_block}\n"
        f"Past Trips & Preferences (Episodic Memory):\n{episodic_block}\n"
        f"STM Context:\n{stm_context}\n\n"
        f"Flights:\n{state.get('flight_results') or 'Not requested'}\n\n"
        f"Hotels:\n{state.get('hotel_results') or 'Not requested'}\n\n"
        f"Weather:\n{state.get('weather_results') or 'Not requested'}"
        f"{fix_block}"
    )

    # --- Primary path: LLM + MCP tools ------------------------------------
    text, calls = run_mcp_agent(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        tools=itinerary_tools,
        allowed_names=ITINERARY_ALLOWED_TOOLS,
        llm=fast_llm,
        label="itinerary_agent",
    )

    # --- Fallback: build itinerary directly with LLM if MCP was unavailable
    if not text:
        try:
            response = retry_call(
                fast_llm.invoke,
                [
                    SystemMessage(
                        content="You are an expert, weather-aware travel itinerary planner." + procedural_block
                    ),
                    HumanMessage(content=user_prompt),
                ],
                retries=2,
                label="itinerary_agent:fallback",
            )
            text = extract_text(response)
            calls += 1
        except Exception as exc:
            print(f"[Itinerary Agent] Fallback LLM failed: {exc}", file=sys.stderr)
            text = "Draft itinerary is temporarily unavailable. Please try again in a moment."

    # --- Persist results back into shared state ---------------------------
    return {
        "itinerary_plan": (text or "")[:3200],
        "llm_calls": calls,
        "agent_trace": ["itinerary_agent:reoptimize" if fix_block else "itinerary_agent"],
    }