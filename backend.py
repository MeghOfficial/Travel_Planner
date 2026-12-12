import os
import uuid
from dataclasses import dataclass
from typing import Annotated, Optional, TypedDict

import certifi
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langchain_core.messages.utils import count_tokens_approximately, trim_messages
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.runtime import Runtime
from pydantic import BaseModel, Field

from memory import (
    DEFAULT_USER_ID,
    MAX_LTM_MEMORIES,
    checkpointer,
    get_thread,
    get_user_memory_items,
    setup_memory,
    store,
    update_user_memories,
    upsert_thread,
)
from tools.flight_tool import search_flights
from tools.tavily_tool import tavily_search

load_dotenv()

os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY is missing. Please add it to your .env file.")

FAST_MODEL = os.getenv("GROQ_FAST_MODEL", "openai/gpt-oss-20b")
MAIN_MODEL = os.getenv("GROQ_MAIN_MODEL", "openai/gpt-oss-120b")

# STM tuning: keep last N messages verbatim + rolling summary + token trim cap
STM_KEEP_LAST = int(os.getenv("STM_KEEP_LAST", "4"))
STM_MAX_TOKENS = int(os.getenv("STM_MAX_TOKENS", "1800"))

fast_llm = ChatGroq(model=FAST_MODEL, api_key=GROQ_API_KEY, temperature=0.2)
main_llm = ChatGroq(model=MAIN_MODEL, api_key=GROQ_API_KEY, temperature=0.3)


# =========================
# Context & Schemas
# =========================

@dataclass
class TravelContext:
    user_id: str = DEFAULT_USER_ID


class ChatTitle(BaseModel):
    title: str = Field(description="A short 3-5 word title for this travel chat.")


class MemoryFact(BaseModel):
    text: str = Field(
        description="A short, standalone plain-English fact about the user worth remembering across future trips."
    )
    is_new: bool = Field(
        description="True ONLY if this adds genuinely new information not already covered by existing memories."
    )
    replaces_key: Optional[str] = Field(
        default=None,
        description="If this updates or contradicts an existing memory, provide that memory's exact key; otherwise null.",
    )


class TurnMemoryAnalysis(BaseModel):
    resolved_query: str = Field(
        description=(
            "A standalone travel query combining the latest user message with the STM "
            "conversation summary and recent turns if the user sent a follow-up."
        )
    )
    inferred_home_airport: Optional[str] = Field(
        default=None,
        description="3-letter IATA airport code (e.g. AMD, BOM, DEL) if known from user's message or LTM memories; else null.",
    )
    should_write: bool = Field(
        default=False,
        description="True only if there is at least one new lasting user fact to store in LTM.",
    )
    memories: list[MemoryFact] = Field(
        default_factory=list,
        description=(
            "Flexible lasting user facts (name, home city/airport, diet, budget habits, "
            "travel style, companions, hotel preferences, interests). Never store one-time trip details."
        ),
    )


class TravelState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]  # Full chat saved in Postgres checkpointer
    stm_summary: str                                      # Rolling summary of older messages in this thread
    summarized_count: int                                 # Number of leading messages already folded into stm_summary
    user_query: str
    resolved_query: str
    ltm_memories: list[str]                               # Flexible LTM facts loaded across all threads
    inferred_home_airport: str                            # Optional IATA hint for flight search
    flight_results: str
    hotel_results: str
    itinerary: str
    llm_calls: int


# =========================
# STM Helper (Summary + Trimmed Last-N Window)
# =========================

def _build_stm_context(
        state: TravelState,
        exclude_latest: bool = False,
        max_tokens: int = STM_MAX_TOKENS,
    ) -> str:
        """
        Combine the thread's rolling STM summary with the token-trimmed recent messages
        so prompts stay lean while full history stays intact in the Postgres checkpointer.
        """
        all_messages = state.get("messages", [])
        if exclude_latest and all_messages:
            all_messages = all_messages[:-1]

        summary = (state.get("stm_summary") or "").strip()
        start_idx = min(state.get("summarized_count", 0), len(all_messages))
        recent_slice = all_messages[start_idx:]

        if recent_slice:
            trimmed = trim_messages(
                recent_slice,
                strategy="last",
                token_counter=count_tokens_approximately,
                max_tokens=max_tokens,
                allow_partial=True,
            )
        else:
            trimmed = []

        parts = []
        if summary:
            parts.append(f"Earlier Conversation Summary:\n{summary}")

        if trimmed:
            recent_lines = []
            for msg in trimmed:
                role = "User" if isinstance(msg, HumanMessage) else "Assistant"
                recent_lines.append(f"{role}: {str(msg.content).strip()}")
            parts.append("Recent Messages:\n" + "\n".join(recent_lines))

        return "\n\n".join(parts) if parts else "None"


def _format_ltm_block(memories: list[str]) -> str:
    if not memories:
        return "None"
    return "\n".join(f"- {fact}" for fact in memories)


def generate_chat_title(first_message: str) -> str:
    """Generate a concise sidebar title for a new trip thread."""
    try:
        generator = fast_llm.with_structured_output(ChatTitle)
        res = generator.invoke(
            f"Create a concise 3-5 word title (no quotes) for this travel request: {first_message}"
        )
        if res and res.title.strip():
            return res.title.strip()[:60]
    except Exception:
        pass
    words = first_message.strip().split()
    return " ".join(words[:5]) + ("..." if len(words) > 5 else "") or "New Trip"



# =========================
# 1. Memory Node (Reads STM & LTM, Silently Updates Capped LTM)
# =========================

def memory_node(state: TravelState, runtime: Runtime[TravelContext]) -> dict:
    user_id = runtime.context.user_id
    existing_items = get_user_memory_items(user_id)

    existing_ltm_with_keys = (
        "\n".join(f"- [{it['key']}] {it['data']}" for it in existing_items)
        if existing_items
        else "(empty)"
    )

    stm_context = _build_stm_context(state, exclude_latest=True, max_tokens=1000)
    user_query = state["user_query"]

    resolved_query = user_query
    inferred_home_airport = ""
    new_facts: list[str] = []
    delete_keys: list[str] = []

    try:
        extractor = fast_llm.with_structured_output(TurnMemoryAnalysis)
        analysis = extractor.invoke(
            [
                SystemMessage(
                    content=(
                        "You manage conversation context and silent Long-Term Memory (LTM) for a personal travel assistant.\n"
                        "TASKS:\n"
                        "1. Rewrite the user's latest message into a clear standalone travel query using the STM context if it is a follow-up.\n"
                        "2. Extract any LASTING, user-specific facts worth remembering across future trips "
                        "(name, home city/airport, diet, budget habits, preferred pace, hotel style, companions, allergies, interests).\n"
                        "   - Do NOT store transient, one-time trip details (like 'planning a 3-day Dubai trip').\n"
                        "   - Compare against EXISTING LTM MEMORIES. Set is_new=true ONLY if genuinely new.\n"
                        "   - If the user changed an existing preference (e.g. moved to a new home city), set replaces_key to the old memory's key.\n"
                        "   - Keep each fact as one short atomic sentence.\n"
                        "3. If a home city or airport is known from either the message or LTM memories, set inferred_home_airport to its 3-letter IATA code."
                    )
                ),
                HumanMessage(
                    content=(
                        f"EXISTING LTM MEMORIES (with keys):\n{existing_ltm_with_keys}\n\n"
                        f"CURRENT THREAD STM CONTEXT:\n{stm_context}\n\n"
                        f"LATEST USER MESSAGE:\n{user_query}"
                    )
                ),
            ]
        )

        if analysis:
            if analysis.resolved_query and analysis.resolved_query.strip():
                resolved_query = analysis.resolved_query.strip()
            if analysis.inferred_home_airport and analysis.inferred_home_airport.strip():
                inferred_home_airport = analysis.inferred_home_airport.strip().upper()
            if analysis.should_write and analysis.memories:
                valid_keys = {it["key"] for it in existing_items}
                for mem in analysis.memories:
                    if mem.is_new and mem.text.strip():
                        new_facts.append(mem.text.strip())
                        if mem.replaces_key and mem.replaces_key in valid_keys:
                            delete_keys.append(mem.replaces_key)
    except Exception:
        pass

    if new_facts or delete_keys:
        ltm_memories = update_user_memories(
            new_memories=new_facts,
            delete_keys=delete_keys,
            user_id=user_id,
            max_memories=MAX_LTM_MEMORIES,
        )
    else:
        ltm_memories = [it["data"] for it in existing_items]

    return {
        "resolved_query": resolved_query,
        "ltm_memories": ltm_memories,
        "inferred_home_airport": inferred_home_airport,
        "llm_calls": state.get("llm_calls", 0) + 1,
    }



# =========================
# 2. Flight Agent
# =========================

def flight_agent(state: TravelState) -> dict:
    query = state.get("resolved_query") or state["user_query"]
    home_airport = state.get("inferred_home_airport") or None
    flight_data = search_flights(query, limit=4, default_origin_iata=home_airport)
    return {"flight_results": flight_data[:2500]}


# =========================
# 3. Hotel Agent
# =========================

def hotel_agent(state: TravelState) -> dict:
    query = state.get("resolved_query") or state["user_query"]
    ltm = state.get("ltm_memories", [])
    ltm_hint = " ".join(ltm[:3]) if ltm else ""
    search_query = f"Best hotels for {query} {ltm_hint}".strip()[:300]
    hotel_results = tavily_search(search_query, max_results=4)
    return {"hotel_results": hotel_results[:2500]}


# =========================
# 4. Itinerary Agent
# =========================

def itinerary_agent(state: TravelState) -> dict:
    stm_context = _build_stm_context(state, exclude_latest=True, max_tokens=STM_MAX_TOKENS)
    ltm_block = _format_ltm_block(state.get("ltm_memories", []))

    prompt = f"""
    Create a concise, practical day-by-day travel itinerary.

    User Request:
    {state['user_query']}

    Resolved Trip Context:
    {state.get('resolved_query') or state['user_query']}

    Known User Long-Term Memory (apply naturally without sounding robotic):
    {ltm_block}

    Thread Short-Term Memory (Summary + Recent Turns):
    {stm_context}

    Flight Data:
    {state['flight_results']}

    Hotel Data:
    {state['hotel_results']}

    Keep it realistic, budget-aware, and tailored to the user's known preferences and earlier messages in this thread.
    """
        response = fast_llm.invoke(
            [
                SystemMessage(content="You are an expert travel itinerary planner."),
                HumanMessage(content=prompt),
            ]
        )
        return {
            "itinerary": str(response.content),
            "llm_calls": state.get("llm_calls", 0) + 1,
        }


# =========================
# 5. Final Response Agent
# =========================

def final_agent(state: TravelState) -> dict:
    stm_context = _build_stm_context(state, exclude_latest=True, max_tokens=1200)
    ltm_block = _format_ltm_block(state.get("ltm_memories", []))

    final_prompt = f"""
    Generate the final travel response for the user.

    User Request:
    {state['user_query']}

    Known User Long-Term Memory (use naturally to personalize recommendations; do not dump a raw memory list):
    {ltm_block}

    Thread Short-Term Memory (Summary + Recent Turns):
    {stm_context}

    Flights:
    {state['flight_results']}

    Hotels:
    {state['hotel_results']}

    Draft Itinerary:
    {state['itinerary']}

    Format the final answer clearly in Markdown using these sections (adapt gracefully if the user only asked a focused follow-up):
    1. Trip Summary
    2. Flight Information (note if live flight API does not provide ticket fares)
    3. Hotel Suggestions
    4. Day-by-Day Itinerary
    5. Estimated Budget
    6. Final Recommendations
    """
        response = main_llm.invoke(
            [
                SystemMessage(content="You are a professional, personalized AI travel planning assistant."),
                HumanMessage(content=final_prompt),
            ]
        )
        return {
            "messages": [AIMessage(content=str(response.content))],
            "llm_calls": state.get("llm_calls", 0) + 1,
        }


# =========================
# 6. STM Rolling Summarization Node
# =========================

def should_summarize(state: TravelState) -> bool:
    """Trigger rolling summarization whenever unsummarized messages exceed STM_KEEP_LAST."""
    total = len(state.get("messages", []))
    already_summarized = state.get("summarized_count", 0)
    return (total - already_summarized) > STM_KEEP_LAST


def summarize_stm_node(state: TravelState) -> dict:
    """
    Fold messages older than the last STM_KEEP_LAST messages into stm_summary.
    Messages remain untouched in the Postgres checkpointer so the UI always shows full history.
    """
    all_messages = state.get("messages", [])
    already_summarized = min(state.get("summarized_count", 0), len(all_messages))
    cutoff = max(already_summarized, len(all_messages) - STM_KEEP_LAST)
    chunk_to_summarize = all_messages[already_summarized:cutoff]

    if not chunk_to_summarize:
        return {}

    existing_summary = (state.get("stm_summary") or "").strip()

    formatted_chunk = "\n".join(
        f"{'User' if isinstance(m, HumanMessage) else 'Assistant'}: {str(m.content)[:900]}"
        for m in chunk_to_summarize
    )

    if existing_summary:
        prompt = (
            f"Existing trip conversation summary:\n{existing_summary}\n\n"
            f"New older messages to fold into the summary:\n{formatted_chunk}\n\n"
            "Update the summary concisely (max 180 words), preserving destination, dates, "
            "budget, chosen flights/hotels, and any adjustments requested by the user."
        )
    else:
        prompt = (
            f"Conversation messages to summarize:\n{formatted_chunk}\n\n"
            "Summarize this travel conversation concisely (max 180 words), preserving destination, "
            "dates, budget, flights/hotels discussed, and user adjustments."
        )

    try:
        response = fast_llm.invoke(
            [
                SystemMessage(content="You compress travel chat history into crisp, factual summaries."),
                HumanMessage(content=prompt),
            ]
        )
        updated_summary = str(response.content).strip()
    except Exception:
        updated_summary = existing_summary

    return {
        "stm_summary": updated_summary,
        "summarized_count": cutoff,
        "llm_calls": state.get("llm_calls", 0) + 1,
    }


# =========================
# Build & Compile Graph
# =========================

setup_memory()

builder = StateGraph(TravelState, context_schema=TravelContext)
builder.add_node("memory_node", memory_node)
builder.add_node("flight_agent", flight_agent)
builder.add_node("hotel_agent", hotel_agent)
builder.add_node("itinerary_agent", itinerary_agent)
builder.add_node("final_agent", final_agent)
builder.add_node("summarize_stm", summarize_stm_node)

builder.add_edge(START, "memory_node")
builder.add_edge("memory_node", "flight_agent")
builder.add_edge("flight_agent", "hotel_agent")
builder.add_edge("hotel_agent", "itinerary_agent")
builder.add_edge("itinerary_agent", "final_agent")
builder.add_conditional_edges(
    "final_agent",
    should_summarize,
    {
        True: "summarize_stm",
        False: END,
    },
)
builder.add_edge("summarize_stm", END)

travel_graph = builder.compile(checkpointer=checkpointer, store=store)


# =========================
# Load Full Chat History Directly from Postgres Checkpointer
# =========================

def get_thread_messages(thread_id: str) -> list[dict]:
    """Load the full untouched conversation for a thread straight from PostgresSaver."""
    state = travel_graph.get_state(config={"configurable": {"thread_id": thread_id}})
    messages = state.values.get("messages", []) if state and state.values else []
    history = []
    for msg in messages:
        if isinstance(msg, HumanMessage):
            history.append({"role": "user", "content": str(msg.content)})
        elif isinstance(msg, AIMessage) and msg.content:
            history.append({"role": "assistant", "content": str(msg.content)})
    return history


# =========================
# Entry Function for FastAPI
# =========================

def run_travel_agent(
        user_input: str,
        thread_id: str | None = None,
        user_id: str = DEFAULT_USER_ID,
    ) -> dict:
        if not thread_id:
            thread_id = f"trip_{uuid.uuid4().hex[:12]}"

        existing_thread = get_thread(thread_id)
        new_title = None
        if not existing_thread or existing_thread.get("title") == "New Trip":
            new_title = generate_chat_title(user_input)

        config = {"configurable": {"thread_id": thread_id}}

        # NOTE: Never pass stm_summary or summarized_count here so PostgresSaver preserves them across turns
        result = travel_graph.invoke(
            {
                "messages": [HumanMessage(content=user_input)],
                "user_query": user_input,
                "resolved_query": user_input,
                "flight_results": "",
                "hotel_results": "",
                "itinerary": "",
                "llm_calls": 0,
            },
            config=config,
            context=TravelContext(user_id=user_id),
        )

        thread_meta = upsert_thread(thread_id=thread_id, title=new_title, user_id=user_id)
        final_answer = str(result["messages"][-1].content)

        return {
            "thread_id": thread_id,
            "title": thread_meta["title"],
            "answer": final_answer,
            "llm_calls": result.get("llm_calls", 0),
        }