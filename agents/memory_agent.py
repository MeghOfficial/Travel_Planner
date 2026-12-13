"""
agents/memory_agent.py
----------------------
Single Responsibility: Manage both Long-Term and Short-Term Memory.
  - memory_node: Loads CoALA Tri-Memory (Semantic, Episodic, Procedural) from Neon Postgres,
    rewrites follow-up messages into full standalone queries, and saves new lasting preferences.
  - should_summarize / summarize_stm_node: Compresses older messages in long threads so
    prompts stay small, fast, and within token limits.
"""

import sys
from typing import Literal, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.runtime import Runtime
from pydantic import BaseModel, Field

from agents.llm_config import STM_KEEP_LAST, fast_llm
from agents.state import TravelContext, TravelState
from agents.utils import build_stm_context, extract_text
from memory import get_tri_memory_items, update_tri_memory_bucket
from retry_utils import retry_call


# =====================================================================
# Structured Schemas for Tri-Memory Extraction
# =====================================================================

class TriMemoryItem(BaseModel):
    """A single classified memory item destined for one Tri-Memory bucket."""

    memory_type: Literal["semantic", "episodic", "procedural"] = Field(
        description=(
            "Bucket for this memory:\n"
            "- 'semantic': lasting personal facts (name, home city/airport, diet, budget tier, companions)\n"
            "- 'episodic': past trips taken or explicit likes/dislikes from prior trips\n"
            "- 'procedural': behavioral rules for HOW to plan or format trips "
            "(e.g., 'Never schedule mornings before 10 AM', 'Always show budget in a Markdown table')"
        )
    )
    text: str = Field(
        description="Short, standalone plain-English fact, trip experience, or planning rule."
    )
    is_new: bool = Field(
        description="True ONLY if genuinely new or updated compared to existing memories in that bucket."
    )
    replaces_key: Optional[str] = Field(
        default=None,
        description="Exact existing key to replace if updating/contradicting an old entry; else null.",
    )


class TurnMemoryAnalysis(BaseModel):
    """Structured output of the per-turn memory extraction LLM call."""

    resolved_query: str = Field(
        description=(
            "A standalone travel query combining the latest user message with the STM "
            "conversation summary and recent turns if the user sent a follow-up."
        )
    )
    inferred_home_airport: Optional[str] = Field(
        default=None,
        description="3-letter IATA airport code (e.g. AMD, BOM, DEL) if known from message or Semantic Memory; else null.",
    )
    should_write: bool = Field(
        default=False,
        description="True only if there is at least one genuinely new semantic, episodic, or procedural memory to save.",
    )
    memories: list[TriMemoryItem] = Field(
        default_factory=list,
        description="Classified Tri-Memory updates. Do NOT store one-time logistics of the current active trip here.",
    )


# =====================================================================
# Node 1: Tri-Memory Loader & Updater (Runs After Input Guardrail)
# =====================================================================

def memory_node(state: TravelState, runtime: Runtime[TravelContext]) -> dict:
    """Read Tri-Memory from Neon Postgres, resolve follow-ups, and save any new preferences."""
    user_id = runtime.context.user_id

    # Read existing memories (retry once in case Neon free-tier DB was sleeping)
    try:
        existing = retry_call(
            get_tri_memory_items,
            user_id,
            retries=1,
            label="neon:load_tri_memory",
        )
    except Exception as exc:
        print(f"[Tri-Memory] Read error (continuing with empty memory): {exc}", file=sys.stderr)
        existing = {"semantic": [], "episodic": [], "procedural": []}

    # Helper: pretty-print a memory bucket as a bullet list with keys
    def _fmt_bucket(items: list[dict]) -> str:
        return "\n".join(f"- [{it['key']}] {it['data']}" for it in items) if items else "(empty)"

    stm_context = build_stm_context(state, exclude_latest=True, max_tokens=1000)
    user_query = state["user_query"]

    # Defaults if the LLM call fails or returns nothing useful
    resolved_query = user_query
    inferred_home_airport = state.get("inferred_home_airport") or ""

    new_by_bucket: dict[str, list[str]] = {"semantic": [], "episodic": [], "procedural": []}
    del_by_bucket: dict[str, list[str]] = {"semantic": [], "episodic": [], "procedural": []}

    # Ask Gemini to resolve follow-ups + classify any new lasting memories
    try:
        extractor = fast_llm.with_structured_output(TurnMemoryAnalysis)
        analysis = retry_call(
            extractor.invoke,
            [
                SystemMessage(
                    content=(
                        "You manage Short-Term Context and CoALA Tri-Memory (Semantic, Episodic, Procedural) for TripMate AI.\n"
                        "TASKS:\n"
                        "1. Rewrite the latest message into a clear standalone travel query using STM if it is a follow-up.\n"
                        "2. Classify lasting memories into the right bucket:\n"
                        "   - semantic: stable profile facts (name, home city/airport, diet, budget habit, companions).\n"
                        "   - episodic: past trips the user already took or explicit likes/dislikes from past trips.\n"
                        "   - procedural: explicit rules or corrections on HOW the AI should plan/format "
                        "(e.g., 'no mornings before 10 AM', 'always include flight layovers', 'use tables for budgets').\n"
                        "   Only mark is_new=true if genuinely new; set replaces_key if updating an old entry.\n"
                        "3. Extract inferred_home_airport as a 3-letter IATA code if known."
                    )
                ),
                HumanMessage(
                    content=(
                        f"EXISTING SEMANTIC MEMORY (Facts):\n{_fmt_bucket(existing['semantic'])}\n\n"
                        f"EXISTING EPISODIC MEMORY (Past Trips):\n{_fmt_bucket(existing['episodic'])}\n\n"
                        f"EXISTING PROCEDURAL MEMORY (Planning Rules):\n{_fmt_bucket(existing['procedural'])}\n\n"
                        f"CURRENT THREAD STM CONTEXT:\n{stm_context}\n\n"
                        f"LATEST USER MESSAGE:\n{user_query}"
                    )
                ),
            ],
            retries=2,
            label="tri_memory:extract",
        )

        # Apply whatever the extractor returned (if anything)
        if analysis:
            if analysis.resolved_query and analysis.resolved_query.strip():
                resolved_query = analysis.resolved_query.strip()
            if analysis.inferred_home_airport and analysis.inferred_home_airport.strip():
                inferred_home_airport = analysis.inferred_home_airport.strip().upper()

            if analysis.should_write and analysis.memories:
                # Track valid existing keys so replaces_key can't delete arbitrary entries
                valid_keys = {
                    b: {it["key"] for it in existing[b]}
                    for b in ("semantic", "episodic", "procedural")
                }
                for item in analysis.memories:
                    b = item.memory_type
                    if item.is_new and item.text.strip():
                        new_by_bucket[b].append(item.text.strip())
                        if item.replaces_key and item.replaces_key in valid_keys[b]:
                            del_by_bucket[b].append(item.replaces_key)
    except Exception as exc:
        print(f"[Tri-Memory Node] Extraction error: {exc}", file=sys.stderr)

    # Persist updates only for buckets that actually changed
    final_buckets: dict[str, list[str]] = {}
    for b in ("semantic", "episodic", "procedural"):
        if new_by_bucket[b] or del_by_bucket[b]:
            try:
                final_buckets[b] = retry_call(
                    update_tri_memory_bucket,
                    memory_type=b,
                    new_entries=new_by_bucket[b],
                    delete_keys=del_by_bucket[b],
                    user_id=user_id,
                    retries=1,
                    label=f"neon:write_{b}",
                )
            except Exception as exc:
                # Write failed -> fall back to what was already loaded
                print(f"[Tri-Memory] Write failed for {b}: {exc}", file=sys.stderr)
                final_buckets[b] = [it["data"] for it in existing[b]]
        else:
            final_buckets[b] = [it["data"] for it in existing[b]]

    # Push the refreshed Tri-Memory + resolved query back into shared state
    return {
        "resolved_query": resolved_query,
        "ltm_memories": final_buckets["semantic"],
        "semantic_memories": final_buckets["semantic"],
        "episodic_memories": final_buckets["episodic"],
        "procedural_rules": final_buckets["procedural"],
        "inferred_home_airport": inferred_home_airport,
        "llm_calls": 1,
        "agent_trace": [
            f"tri_memory(S={len(final_buckets['semantic'])},E={len(final_buckets['episodic'])},P={len(final_buckets['procedural'])})"
        ],
    }


# =====================================================================
# Node 2: Rolling Short-Term Memory Summarizer (Runs Only When Chat Grows Long)
# =====================================================================

def should_summarize(state: TravelState) -> bool:
    """Return True when unsummarized messages exceed STM_KEEP_LAST."""
    total = len(state.get("messages", []))
    already_summarized = state.get("summarized_count", 0)
    return (total - already_summarized) > STM_KEEP_LAST


def summarize_stm_node(state: TravelState) -> dict:
    """Fold older chat turns into a compact <=180-word rolling summary."""
    all_messages = state.get("messages", [])
    already_summarized = min(state.get("summarized_count", 0), len(all_messages))

    # Keep the most recent STM_KEEP_LAST messages verbatim; only summarize the older chunk
    cutoff = max(already_summarized, len(all_messages) - STM_KEEP_LAST)
    chunk_to_summarize = all_messages[already_summarized:cutoff]

    if not chunk_to_summarize:
        return {}

    existing_summary = (state.get("stm_summary") or "").strip()

    # Format each old message as "User: ..." / "Assistant: ..."
    formatted_chunk = "\n".join(
        f"{'User' if isinstance(m, HumanMessage) else 'Assistant'}: {extract_text(m)[:900]}"
        for m in chunk_to_summarize
    )

    # Build a prompt that either extends an existing summary or creates a fresh one
    if existing_summary:
        prompt = (
            f"Existing trip conversation summary:\n{existing_summary}\n\n"
            f"New older messages to fold in:\n{formatted_chunk}\n\n"
            "Update concisely (max 180 words), preserving destination, dates, budget, flights/hotels, and user edits."
        )
    else:
        prompt = (
            f"Conversation messages to summarize:\n{formatted_chunk}\n\n"
            "Summarize concisely (max 180 words), preserving destination, dates, budget, flights/hotels, and user edits."
        )

    # Call the LLM; on failure, keep the previous summary so history is never lost
    try:
        response = retry_call(
            fast_llm.invoke,
            [
                SystemMessage(content="You compress travel chat history into crisp, factual summaries."),
                HumanMessage(content=prompt),
            ],
            retries=2,
            label="stm_summarize",
        )
        updated_summary = extract_text(response)
    except Exception as exc:
        print(f"[STM Summarizer] Keeping previous summary due to error: {exc}", file=sys.stderr)
        updated_summary = existing_summary

    return {
        "stm_summary": updated_summary,
        "summarized_count": cutoff,
        "llm_calls": 1,
        "agent_trace": ["summarize_stm"],
    }