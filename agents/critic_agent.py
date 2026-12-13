"""
agents/critic_agent.py
----------------------
Single Responsibility (Evaluator-Optimizer Gate, 0 LLM Calls):
Wraps the deterministic Python rules in root `critic.py` as a LangGraph node.
Checks whether the planned trip broke the user's budget or put outdoor stops
on a rainy day, and routes back ONLY to the responsible specialist (max 1 retry).
"""

from agents.state import TravelState
from critic import evaluate_plan_feasibility


def feasibility_critic_node(state: TravelState) -> dict:
    """Run deterministic budget + weather feasibility checks (0 LLM calls)."""
    retries = state.get("critic_retries", 0)

    # Hard cap: never loop more than once so responses stay fast and predictable
    if retries >= 1:
        return {
            "critic_passed": True,
            "critic_targets": [],
            "agent_trace": ["feasibility_critic:pass(max_retries)"],
        }

    # Delegate to the pure-Python feasibility checker (no LLM involved)
    eval_res = evaluate_plan_feasibility(
        constraints=state.get("trip_constraints") or {},
        user_query=state.get("resolved_query") or state["user_query"],
        budget_analysis=state.get("budget_analysis") or "",
        weather_results=state.get("weather_results") or "",
        itinerary_plan=state.get("itinerary_plan") or "",
    )

    # All constraints satisfied -> let the graph proceed to the final writer
    if eval_res["passed"]:
        return {
            "critic_passed": True,
            "critic_targets": [],
            "critic_feedback": "",
            "agent_trace": ["feasibility_critic:pass"],
        }

    # Constraints violated -> return targeted feedback for one re-optimization pass
    return {
        "critic_passed": False,
        "critic_retries": retries + 1,
        "critic_targets": eval_res["targets"],
        "critic_feedback": eval_res["feedback"],
        "agent_trace": [f"feasibility_critic:retry({','.join(eval_res['targets'])})"],
    }


def route_after_critic(state: TravelState) -> str:
    """
    Decide next node after Feasibility Critic:
      - Passed -> go write the final answer (`final_agent`)
      - Budget overrun -> re-search cheaper stays in `hotel_agent` (which flows back through Wave 2)
      - Weather-only conflict -> jump straight to `itinerary_agent` to swap rainy-day stops
    """
    # Passed checks or retry budget exhausted -> finalize
    if state.get("critic_passed", True):
        return "final_agent"

    # Route back to the specific specialist that can fix the flagged issue
    targets = state.get("critic_targets") or []
    if "hotel_agent" in targets:
        return "hotel_agent"
    if "itinerary_agent" in targets:
        return "itinerary_agent"
    return "final_agent"