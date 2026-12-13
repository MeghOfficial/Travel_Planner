"""
agents/hotel_agent.py
---------------------
Single Responsibility (Wave 1 + Critic Re-Optimization): Find matched hotels
and neighborhoods via trivago + Tavily MCP tools. If Feasibility Critic loops
back due to a budget overrun, this agent re-searches cheaper stays automatically.
"""

import datetime
import sys

from agents.llm_config import fast_llm
from agents.state import TravelState
from agents.utils import (
    format_bullets,
    format_constraints,
    format_critic_fix,
    run_mcp_agent,
)
from mcp_client import get_server_tools
from retry_utils import retry_call
from tools.tavily_tool import tavily_search as fallback_tavily_search

# Only these three MCP tools are allowed inside this specialist (Layer 2 Action Guardrail)
HOTEL_ALLOWED_TOOLS = {
    "trivago_trivago-accommodation-search",
    "trivago_trivago-accommodation-radius-search",
    "tavily_tavily_search",
}


def hotel_agent(state: TravelState) -> dict:
    """Search live hotel rates and areas matching the user's budget and preferences."""
    # --- Default check-in / check-out dates (from constraints, else +14 days) ---
    today = datetime.date.today()
    constraints = state.get("trip_constraints") or {}

    default_checkin = constraints.get("start_date") or (today + datetime.timedelta(days=14)).isoformat()
    default_checkout = constraints.get("end_date") or (today + datetime.timedelta(days=18)).isoformat()

    # --- Gather context blocks used in the prompt --------------------------
    query = state.get("resolved_query") or state["user_query"]
    semantic_block = format_bullets(state.get("semantic_memories") or state.get("ltm_memories", []))
    episodic_block = format_bullets(state.get("episodic_memories", []))
    fix_block = format_critic_fix(state)

    # Load only hotel-related MCP tools; fall back cleanly if a remote server is unreachable
    try:
        hotel_tools = get_server_tools(
            "trivago", "tavily", allow_names=HOTEL_ALLOWED_TOOLS
        )
    except Exception as exc:
        print(f"[Hotel Agent] Failed to load MCP tools: {exc}", file=sys.stderr)
        hotel_tools = []

    # --- Prompt the LLM with hotel-specific instructions -------------------
    system_prompt = (
        f"You are the Hotel & Stay Specialist Agent. Today is {today.isoformat()}.\n"
        f"Use `trivago_trivago-accommodation-search` (or `trivago_trivago-accommodation-radius-search` if a landmark is named) "
        f"with check-in {default_checkin} and check-out {default_checkout} for live nightly rates. "
        "Use `tavily_tavily_search` if neighborhood or budget-stay context is needed.\n"
        "Return 3-5 matched hotels (name, area, approximate nightly price, rating, why it fits)."
    )

    user_prompt = (
        f"Trip request: {query}\n"
        f"Constraints:\n{format_constraints(constraints)}\n"
        f"User Preferences (Semantic Memory):\n{semantic_block}\n"
        f"Past Trips (Episodic Memory):\n{episodic_block}"
        f"{fix_block}"
    )

    # --- Primary path: LLM + MCP tools -------------------------------------
    text, calls = run_mcp_agent(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        tools=hotel_tools,
        allowed_names=HOTEL_ALLOWED_TOOLS,
        llm=fast_llm,
        label="hotel_agent",
    )

    # --- Fallback: direct Tavily search if MCP returned nothing -----------
    if not text:
        try:
            # Bias the fallback query toward cheaper stays when the critic asked for a fix
            fallback_query = (
                f"Cheapest budget hotels for {query}"
                if fix_block
                else f"Best hotels for {query}"
            )
            text = retry_call(
                fallback_tavily_search,
                fallback_query,
                max_results=4,
                retries=1,
                label="hotel_agent:fallback",
            )
        except Exception as exc:
            print(f"[Hotel Agent] Fallback search failed: {exc}", file=sys.stderr)
            text = "Live hotel rates are temporarily unavailable. Please check trivago or Booking.com for current nightly prices."

    # --- Persist results back into shared state ---------------------------
    return {
        "hotel_results": (text or "")[:2800],
        "llm_calls": calls,
        "agent_trace": ["hotel_agent:reoptimize" if fix_block else "hotel_agent"],
    }