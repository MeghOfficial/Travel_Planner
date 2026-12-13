"""
agents/budget_agent.py
----------------------
Single Responsibility (Wave 2): Convert foreign flight/hotel prices into INR,
check seasonal hotel price trends via MCP, and build a clear trip cost breakdown.
Also outputs two internal integer tags at the bottom so `feasibility_critic`
can verify the user's budget deterministically with 0 extra LLM calls.
"""

import sys

from langchain_core.messages import HumanMessage, SystemMessage

from agents.llm_config import fast_llm
from agents.state import TravelState
from agents.utils import (
    extract_text,
    format_bullets,
    format_constraints,
    format_critic_fix,
    format_procedural_rules,
    run_mcp_agent,
)
from mcp_client import get_server_tools
from retry_utils import retry_call

# Only currency conversion and hotel price trends are allowed here (Layer 2 Guardrail)
BUDGET_ALLOWED_TOOLS = {
    "travel_utils_convert_currency",
    "trivago_trivago-destination-price-trends",
}


def budget_agent(state: TravelState) -> dict:
    """Calculate a grounded trip budget breakdown in INR (or the user's currency)."""
    # --- Gather context from state ------------------------------------------
    query = state.get("resolved_query") or state["user_query"]
    constraints = state.get("trip_constraints") or {}
    semantic_block = format_bullets(state.get("semantic_memories") or state.get("ltm_memories", []))
    procedural_block = format_procedural_rules(state.get("procedural_rules", []))
    fix_block = format_critic_fix(state)

    # --- Load only the two MCP tools this agent is allowed to use ----------
    try:
        budget_tools = get_server_tools(
            "travel_utils", "trivago", allow_names=BUDGET_ALLOWED_TOOLS
        )
    except Exception as exc:
        print(f"[Budget Agent] Failed to load MCP tools: {exc}", file=sys.stderr)
        budget_tools = []

    # --- System prompt: role + required output tags ------------------------
    system_prompt = (
        "You are the Travel Budget & Pricing Specialist Agent.\n"
        "Use `travel_utils_convert_currency` to convert any foreign flight/hotel prices accurately into INR "
        "(or the user's requested currency), and optionally `trivago_trivago-destination-price-trends` "
        "to check seasonal accommodation price spikes.\n"
        "Produce a crisp cost breakdown (flights, accommodation, food/local transit, activities, total) "
        "and practical money-saving tips.\n"
        "At the very end of your response, ALWAYS add these two exact plain-text lines (integers in INR only, no commas):\n"
        "FLIGHT_COST_INR: <integer_or_0>\n"
        "ESTIMATED_TOTAL_INR: <integer>"
        + procedural_block
    )

    # --- User prompt: trip request + prior research + critic feedback ------
    user_prompt = (
        f"Trip Request: {query}\n"
        f"Constraints:\n{format_constraints(constraints)}\n"
        f"User Travel Profile (Semantic Memory):\n{semantic_block}\n\n"
        f"Flight Research:\n{state.get('flight_results') or 'None'}\n\n"
        f"Hotel Research:\n{state.get('hotel_results') or 'None'}"
        f"{fix_block}"
    )

    # --- Primary path: LLM + MCP tools ------------------------------------
    text, calls = run_mcp_agent(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        tools=budget_tools,
        allowed_names=BUDGET_ALLOWED_TOOLS,
        llm=fast_llm,
        label="budget_agent",
    )

    # --- Fallback: plain LLM if MCP tools were unavailable or returned empty
    if not text:
        try:
            response = retry_call(
                fast_llm.invoke,
                [
                    SystemMessage(
                        content=(
                            "You are a concise travel budget analyst. Estimate costs in INR from the research provided.\n"
                            "At the very end, include exact plain-text lines:\n"
                            "FLIGHT_COST_INR: <integer_or_0>\n"
                            "ESTIMATED_TOTAL_INR: <integer>"
                            + procedural_block
                        )
                    ),
                    HumanMessage(content=user_prompt),
                ],
                retries=2,
                label="budget_agent:fallback",
            )
            text = extract_text(response)
            calls += 1
        except Exception as exc:
            print(f"[Budget Agent] Fallback LLM failed: {exc}", file=sys.stderr)
            text = "Budget breakdown is temporarily unavailable. Please review the flight and hotel prices directly."

    # --- Persist results back into shared state ---------------------------
    return {
        "budget_analysis": (text or "")[:2400],
        "llm_calls": calls,
        "agent_trace": ["budget_agent:reoptimize" if fix_block else "budget_agent"],
    }