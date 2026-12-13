"""
agents/supervisor_agent.py
--------------------------
Single Responsibility: Decide WHICH specialist agents are actually needed
for the user's request and extract structured trip constraints (dates, budget,
origin, destination) so every specialist works from the same shared plan.
"""

import datetime
import sys
from typing import Optional

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from agents.llm_config import fast_llm
from agents.state import SpecialistName, TravelState, WAVE1_AGENTS, WAVE2_AGENTS
from agents.utils import build_stm_context, format_bullets
from retry_utils import retry_call


# =====================================================================
# Structured Schemas for Supervisor Routing
# =====================================================================

class TripConstraints(BaseModel):
    """Structured trip facts extracted from the user's message."""

    origin_iata: Optional[str] = Field(default=None, description="3-letter origin IATA code if known.")
    destination: Optional[str] = Field(default=None, description="Primary destination city or country.")
    start_date: Optional[str] = Field(default=None, description="Start date YYYY-MM-DD if stated.")
    end_date: Optional[str] = Field(default=None, description="End date YYYY-MM-DD if stated.")
    duration_days: Optional[int] = Field(default=None, description="Trip length in days if stated.")
    budget: Optional[str] = Field(default=None, description="Budget constraint with currency if stated.")
    travelers: Optional[str] = Field(default=None, description="Number/type of travelers (e.g., solo, couple, 2 adults).")
    notes: Optional[str] = Field(default=None, description="Key constraints like vegetarian food, indoor spots, luxury/budget.")


class SupervisorDecision(BaseModel):
    """Structured output of the Supervisor LLM: which agents to run + constraints."""

    selected_agents: list[SpecialistName] = Field(
        default_factory=list,
        description=(
            "Exact minimum subset of specialist agents required for this turn:\n"
            "- flight_agent: live flights, fares, airlines, flight status\n"
            "- hotel_agent: hotels, resorts, stays, neighborhoods\n"
            "- weather_agent: weather forecast, rain chance, climate/packing\n"
            "- budget_agent: total cost breakdown, currency conversion to INR, seasonal hotel price trends\n"
            "- itinerary_agent: day-by-day sightseeing plan, route timing, dining/attraction edits\n"
            "Return [] ONLY if the user just wants a simple conversational answer or reformatting with no new research."
        ),
    )
    trip_constraints: TripConstraints = Field(default_factory=TripConstraints)
    is_new_trip_topic: bool = Field(
        default=False,
        description="True if this starts a brand-new trip or changes destination; False if it is a follow-up edit.",
    )
    reasoning: str = Field(
        description="One concise sentence explaining why these specific agents were selected."
    )


# =====================================================================
# Supervisor & Wave Join Nodes
# =====================================================================

def supervisor_node(state: TravelState) -> dict:
    """Analyze the resolved query and pick the minimum required set of specialist agents."""
    # --- Prepare prompt context --------------------------------------------
    today = datetime.date.today()
    resolved_query = state.get("resolved_query") or state["user_query"]
    stm_context = build_stm_context(state, exclude_latest=True, max_tokens=700)
    semantic_block = format_bullets(state.get("semantic_memories") or state.get("ltm_memories", []))
    episodic_block = format_bullets(state.get("episodic_memories", []))

    # Safe default if Supervisor LLM fails completely: run the full 5-agent pipeline
    selected: list[str] = list(WAVE1_AGENTS) + list(WAVE2_AGENTS)
    constraints: dict = {}
    reasoning = "Full trip planning selected by default."
    is_new_topic = False

    # --- Ask the LLM to route + extract constraints ------------------------
    try:
        planner = fast_llm.with_structured_output(SupervisorDecision)
        decision = retry_call(
            planner.invoke,
            [
                SystemMessage(
                    content=(
                        f"You are the Supervisor Agent for TripMate AI. Today is {today.isoformat()}.\n"
                        "Decide the MINIMUM set of specialist agents required to answer the user's request accurately:\n"
                        "- Full trip plan -> ['flight_agent', 'hotel_agent', 'weather_agent', 'budget_agent', 'itinerary_agent']\n"
                        "- Flights-only question -> ['flight_agent']\n"
                        "- Hotels-only question -> ['hotel_agent']\n"
                        "- Weather / packing question -> ['weather_agent']\n"
                        "- Budget / currency / cost breakdown follow-up -> ['budget_agent']\n"
                        "- Edit existing itinerary (e.g., 'swap Day 2 to indoor spots') -> ['itinerary_agent'] (add 'budget_agent' if costs change)\n"
                        "- Pure formatting / greeting / simple Q&A already answered in STM -> []\n"
                        "Also extract structured trip_constraints and set is_new_trip_topic=True if the user is planning a brand-new trip or changing destination."
                    )
                ),
                HumanMessage(
                    content=(
                        f"Resolved Query:\n{resolved_query}\n\n"
                        f"User Facts (Semantic Memory):\n{semantic_block}\n\n"
                        f"Past Trips (Episodic Memory):\n{episodic_block}\n\n"
                        f"STM Context:\n{stm_context}"
                    )
                ),
            ],
            retries=2,
            label="supervisor",
        )

        # Validate and normalize the LLM's decision before trusting it
        if decision:
            valid_all = set(WAVE1_AGENTS) | set(WAVE2_AGENTS)
            # Drop any unknown agent names and remove duplicates while preserving order
            selected = list(dict.fromkeys(a for a in decision.selected_agents if a in valid_all))
            constraints = decision.trip_constraints.model_dump(exclude_none=True)
            reasoning = decision.reasoning.strip()
            is_new_topic = bool(decision.is_new_trip_topic)
    except Exception as exc:
        # Keep the safe default (all 5 agents) if the Supervisor call fails
        print(f"[Supervisor] Fallback to full pipeline after error: {exc}", file=sys.stderr)

    # --- Build the state update -------------------------------------------
    updates: dict = {
        "selected_agents": selected,
        "trip_constraints": constraints,
        "supervisor_reasoning": reasoning,
        "llm_calls": 1,
        "agent_trace": [f"supervisor({','.join(selected) or 'direct'})"],
    }

    # Clear old flight/hotel/weather/budget data if user switched to a new destination in the same thread
    if is_new_topic:
        updates.update(
            {
                "flight_results": "",
                "hotel_results": "",
                "weather_results": "",
                "budget_analysis": "",
                "itinerary_plan": "",
            }
        )

    return updates


def planning_router_node(state: TravelState) -> dict:
    """
    Rendezvous point (defer=True in backend.py) that waits until all parallel
    Wave 1 agents finish before launching Wave 2 (budget + itinerary).
    """
    # Deferred node: no work needed here, just a join barrier for the graph
    return {}