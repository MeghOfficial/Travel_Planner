"""
agents/final_agent.py
---------------------
Single Responsibility: Combine all specialist outputs + Tri-Memory into one
clear, grounded, Markdown travel response.
Uses Gemini 4 Hydrogen (`main_llm`) with retry + automatic fallback to
Gemini 3.5 Flash-Lite (`fast_llm`) if the main model is temporarily unavailable.
"""

import sys

from langchain_core.messages import HumanMessage, SystemMessage

from agents.llm_config import fast_llm, main_llm
from agents.state import TravelState
from agents.utils import (
    build_stm_context,
    extract_text,
    format_bullets,
    format_procedural_rules,
)
from retry_utils import retry_call


def final_agent(state: TravelState) -> dict:
    """Write the polished final travel answer grounded strictly in specialist research."""
    # --- Gather memory/context blocks used in the prompt -------------------
    stm_context = build_stm_context(state, exclude_latest=True, max_tokens=1200)
    semantic_block = format_bullets(state.get("semantic_memories") or state.get("ltm_memories", []))
    episodic_block = format_bullets(state.get("episodic_memories", []))
    procedural_block = format_procedural_rules(state.get("procedural_rules", []))

    selected = state.get("selected_agents") or []
    retry_feedback = (state.get("output_feedback") or "").strip()

    # Optional correction block injected when the Output Guardrail asked for a retry
    feedback_block = ""
    if retry_feedback:
        feedback_block = (
            f"\nIMPORTANT CORRECTION FROM OUTPUT GUARDRAIL (fix these issues strictly):\n{retry_feedback}\n"
        )

    # --- Build the main generation prompt ---------------------------------
    final_prompt = f"""
Generate the final travel response for the user in clean Markdown.

User Request:
{state['user_query']}

Supervisor Agents Executed This Turn:
{', '.join(selected) if selected else 'Direct conversational response'}

Semantic Memory (User Profile Facts — apply naturally without dumping a raw list):
{semantic_block}

Episodic Memory (Past Trips & Experiences):
{episodic_block}

Thread Short-Term Memory:
{stm_context}

Flight Research:
{state.get('flight_results') or 'N/A'}

Hotel Research:
{state.get('hotel_results') or 'N/A'}

Weather Forecast:
{state.get('weather_results') or 'N/A'}

Budget Analysis:
{state.get('budget_analysis') or 'N/A'}

Draft Itinerary:
{state.get('itinerary_plan') or 'N/A'}
{feedback_block}
Formatting Rules:
- Stay strictly grounded in the research above. Never invent flight prices, booking URLs, or weather figures that contradict the tool outputs.
- Never include internal tags like FLIGHT_COST_INR or ESTIMATED_TOTAL_INR in your response.
- If the user asked for a full trip plan, include clear sections: Trip Summary, Flight Information, Hotel Suggestions, Weather & Packing Tips, Day-by-Day Itinerary, Estimated Budget, and Final Recommendations.
- If the user asked a focused query (e.g., flights only, weather only, or a Day 2 swap), respond cleanly and directly to that specific scope without padding irrelevant sections.
- Format major sightseeing spots, recommended hotels, and restaurants as clickable Google Maps search links using `[Place Name](https://www.google.com/maps/search/?api=1&query=Place+Name+City)` (use `+` for spaces).
"""

    messages = [
        SystemMessage(
            content=(
                "You are TripMate AI, a precise, grounded, and personalized AI travel planner."
                + procedural_block
            )
        ),
        HumanMessage(content=final_prompt),
    ]

    # --- Primary call: main model, with automatic fallback ----------------
    used_fallback = False
    try:
        response = retry_call(
            main_llm.invoke,
            messages,
            retries=2,
            label="final_agent:main_llm",
        )
        draft = extract_text(response)
    except Exception as main_exc:
        # Main model unavailable -> retry once with the faster/lighter model
        print(
            f"[Final Agent] Main model failed after retries ({main_exc}); falling back to fast_llm...",
            file=sys.stderr,
        )
        used_fallback = True
        try:
            response = retry_call(
                fast_llm.invoke,
                messages,
                retries=2,
                label="final_agent:fast_llm_fallback",
            )
            draft = extract_text(response)
        except Exception as fallback_exc:
            # Both models failed -> return a friendly, non-hallucinated apology
            print(f"[Final Agent] Fallback model also failed: {fallback_exc}", file=sys.stderr)
            draft = (
                "I'm experiencing a temporary AI service hiccup while assembling your plan. "
                "Please try sending your message again in a few seconds."
            )

    # --- Persist draft + trace tag back into shared state -----------------
    tag = f"final_agent(retry={state.get('output_retries', 0)}{',fallback' if used_fallback else ''})"
    return {
        "draft_answer": draft,
        "llm_calls": 1,
        "agent_trace": [tag],
    }