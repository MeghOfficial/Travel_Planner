"""
agents/__init__.py
------------------
Clean public exports for the `agents` package so `backend.py` stays short and readable.
Re-exports every agent node, state type, and helper used by the graph orchestrator.
"""

# --- Core state & constants ------------------------------------------------
from agents.state import (
    TravelContext,
    TravelState,
    WAVE1_AGENTS,
    WAVE2_AGENTS,
)

# --- Shared helpers --------------------------------------------------------
from agents.utils import extract_chunk_text, extract_text, generate_chat_title

# --- Guardrail nodes -------------------------------------------------------
from agents.guardrail_agents import (
    blocked_response_node,
    input_guardrail_node,
    output_guardrail_node,
)

# --- Memory / STM summarizer ----------------------------------------------
from agents.memory_agent import memory_node, should_summarize, summarize_stm_node

# --- Supervisor & wave router ---------------------------------------------
from agents.supervisor_agent import planning_router_node, supervisor_node

# --- Wave 1 research specialists ------------------------------------------
from agents.flight_agent import flight_agent
from agents.hotel_agent import hotel_agent
from agents.weather_agent import weather_agent

# --- Wave 2 planning specialists ------------------------------------------
from agents.budget_agent import budget_agent
from agents.itinerary_agent import itinerary_agent

# --- Deterministic feasibility critic -------------------------------------
from agents.critic_agent import feasibility_critic_node, route_after_critic

# --- Final writer ----------------------------------------------------------
from agents.final_agent import final_agent


__all__ = [
    "TravelContext",
    "TravelState",
    "WAVE1_AGENTS",
    "WAVE2_AGENTS",
    "blocked_response_node",
    "budget_agent",
    "extract_chunk_text",
    "extract_text",
    "feasibility_critic_node",
    "final_agent",
    "flight_agent",
    "generate_chat_title",
    "hotel_agent",
    "input_guardrail_node",
    "itinerary_agent",
    "memory_node",
    "output_guardrail_node",
    "planning_router_node",
    "route_after_critic",
    "should_summarize",
    "summarize_stm_node",
    "supervisor_node",
    "weather_agent",
]