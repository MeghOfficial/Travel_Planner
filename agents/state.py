"""
agents/state.py
---------------
Defines the shared data contract for the whole agent graph: the TravelState
TypedDict (all fields passed between nodes), the TravelContext runtime object
(user_id), parallel-safe reducers for counters/traces, and the Wave 1 / Wave 2
agent groupings used by the Supervisor router.
"""

from dataclasses import dataclass
from typing import Annotated, Literal, TypedDict
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from memory import DEFAULT_USER_ID

# Execution waves:
# Wave 1 gathers raw live data in parallel; Wave 2 plans budget & schedule from it.
WAVE1_AGENTS = ("flight_agent", "hotel_agent", "weather_agent")
WAVE2_AGENTS = ("budget_agent", "itinerary_agent")

# Allowed specialist names (used by the Supervisor for type-safe routing)
SpecialistName = Literal[
    "flight_agent",
    "hotel_agent",
    "weather_agent",
    "budget_agent",
    "itinerary_agent",
]


# =====================================================================
# Parallel-Safe Reducers
# When multiple agents run at the same time, LangGraph uses these
# functions to combine their updates cleanly without overwrite conflicts.
# =====================================================================

def add_or_reset(current: int, update: int) -> int:
    """Sum LLM call counts from parallel agents; pass -1 at turn start to reset to 0."""
    if update is None:
        return current or 0
    # Negative sentinel means "this is a new turn, start counting from zero"
    if update < 0:
        return 0
    return (current or 0) + update


def append_or_reset(current: list[str], update: list[str]) -> list[str]:
    """Collect step traces from parallel agents; pass ['__RESET__'] at turn start to clear."""
    # Special sentinel tells the reducer to wipe the trace for a fresh turn
    if update == ["__RESET__"]:
        return []
    return (current or []) + (update or [])


# =====================================================================
# Runtime Context & Graph State
# =====================================================================

@dataclass
class TravelContext:
    """Per-request metadata passed into the graph (not stored inside chat history)."""
    user_id: str = DEFAULT_USER_ID


class TravelState(TypedDict):
    """Shared state passed from node to node during a TripMate AI conversation."""

    # --- Identity & conversation ---
    thread_id: str
    messages: Annotated[list[AnyMessage], add_messages]
    stm_summary: str
    summarized_count: int
    user_query: str
    resolved_query: str
    inferred_home_airport: str

    # CoALA Tri-Memory (Long-Term Memory split into 3 buckets)
    ltm_memories: list[str]         # Alias for semantic_memories (backward-compatible)
    semantic_memories: list[str]    # Stable user facts (home airport, vegetarian, etc.)
    episodic_memories: list[str]    # Summaries of past planned trips & feedback
    procedural_rules: list[str]     # Rules on HOW agents should plan & write

    # Layer 1: Input Guardrail
    blocked: bool
    block_message: str

    # Supervisor Routing Decisions
    selected_agents: list[str]
    trip_constraints: dict
    supervisor_reasoning: str

    # Specialist Research & Planning Outputs (persisted across follow-up edits)
    flight_results: str
    hotel_results: str
    weather_results: str
    budget_analysis: str
    itinerary_plan: str

    # Deterministic Feasibility Critic (0 LLM calls, max 1 re-optimization loop)
    critic_passed: bool
    critic_retries: int
    critic_feedback: str
    critic_targets: list[str]

    # Final Draft + Layer 3 Output Guardrail (max 1 grounding retry)
    draft_answer: str
    output_passed: bool
    output_retries: int
    output_feedback: str

    # Parallel-Safe Observability Counters
    llm_calls: Annotated[int, add_or_reset]
    agent_trace: Annotated[list[str], append_or_reset]