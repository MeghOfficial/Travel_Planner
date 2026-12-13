import datetime
import os
import sys
import uuid
from dataclasses import dataclass
from typing import Annotated, Optional, TypedDict

import certifi
from dotenv import load_dotenv
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
)
from langchain_core.messages.utils import count_tokens_approximately, trim_messages
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.runtime import Runtime
from pydantic import BaseModel, Field

from mcp_client import call_mcp_tool, get_server_tools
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
from tools.flight_tool import search_flights as fallback_search_flights
from tools.tavily_tool import tavily_search as fallback_tavily_search

load_dotenv()

os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

GEMINI_API_KEY = (
    os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
).strip()
if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY is missing. Please add it to your .env file.")

FAST_MODEL = os.getenv("GEMINI_FAST_MODEL", "gemini-3.5-flash-lite")
MAIN_MODEL = os.getenv("GEMINI_MAIN_MODEL", "gemini-4-hydrogen")

# STM tuning: keep last N messages verbatim + rolling summary + token trim cap
STM_KEEP_LAST = int(os.getenv("STM_KEEP_LAST", "4"))
STM_MAX_TOKENS = int(os.getenv("STM_MAX_TOKENS", "1800"))

fast_llm = ChatGoogleGenerativeAI(
    model=FAST_MODEL,
    api_key=GEMINI_API_KEY,
    thinking_level="minimal",
    max_retries=2,
)

# Omit temperature/top_p/top_k on Gemini 4 Hydrogen (uses fixed defaults + thinking_level)
main_llm = ChatGoogleGenerativeAI(
    model=MAIN_MODEL,
    api_key=GEMINI_API_KEY,
    thinking_level="low",
    max_retries=2,
)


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
    stm_summary: str                                      # Rolling summary of older messages
    summarized_count: int                                 # Count of messages folded into stm_summary
    user_query: str
    resolved_query: str
    ltm_memories: list[str]                               # Flexible LTM facts across all threads
    inferred_home_airport: str                            # Optional IATA hint for flight search
    flight_results: str
    hotel_results: str
    weather_results: str                                  # Live forecast from Custom Weather MCP
    itinerary: str
    llm_calls: int


# =========================
# Shared Helpers (Text Extraction, STM, LTM & Scoped MCP Tool Runner)
# =========================

def _extract_text(msg: AnyMessage) -> str:
    """Safely extract plain text from Gemini multi-block or string AIMessage content."""
    if hasattr(msg, "text") and isinstance(msg.text, str) and msg.text.strip():
        return msg.text.strip()
    content = getattr(msg, "content", "")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "\n".join(parts).strip()
    return str(content).strip()


def _build_stm_context(
    state: TravelState,
    exclude_latest: bool = False,
    max_tokens: int = STM_MAX_TOKENS,
) -> str:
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
            recent_lines.append(f"{role}: {_extract_text(msg)}")
        parts.append("Recent Messages:\n" + "\n".join(recent_lines))

    return "\n\n".join(parts) if parts else "None"


def _format_ltm_block(memories: list[str]) -> str:
    if not memories:
        return "None"
    return "\n".join(f"- {fact}" for fact in memories)


def _run_mcp_agent(
    system_prompt: str,
    user_prompt: str,
    tools: list,
    llm=None,
    summarize: bool = True,
    max_tool_chars: int = 3000,
    max_total_chars: int = 5000,
) -> tuple[str, int]:
    """
    Scoped MCP runner:
    1) Single bind_tools pass with ONLY the agent's required tools (max 2 tool calls).
    2) Executes MCP tools and bounds output size.
    3) Optional plain LLM synthesis pass (no tool schemas re-attached).
    """
    if not tools:
        return "", 0

    active_llm = llm or fast_llm
    tool_map = {t.name: t for t in tools}
    llm_with_tools = active_llm.bind_tools(tools)

    calls = 0
    try:
        ai_msg = llm_with_tools.invoke(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt),
            ]
        )
        calls += 1
    except Exception as exc:
        print(f"[MCP Agent] Tool-calling error: {exc}", file=sys.stderr)
        return "", calls

    tool_calls = getattr(ai_msg, "tool_calls", None) or []
    if not tool_calls:
        return _extract_text(ai_msg), calls

    tool_outputs: list[str] = []
    for tc in tool_calls[:2]:
        t_name = tc.get("name", "")
        t_args = tc.get("args") or {}
        if t_name in tool_map:
            try:
                raw = call_mcp_tool(tool_map[t_name], t_args)
                text = str(raw).strip() or "No results returned."
            except Exception as exc:
                text = f"Tool error ({t_name}): {exc}"
        else:
            text = f"Unknown tool: {t_name}"

        tool_outputs.append(f"[{t_name}]\n{text[:max_tool_chars]}")

    combined_output = "\n\n".join(tool_outputs)[:max_total_chars]

    if not summarize:
        return combined_output, calls

    try:
        summary_msg = active_llm.invoke(
            [
                SystemMessage(content="Extract and summarize the key travel facts concisely in bullets."),
                HumanMessage(content=f"Request: {user_prompt}\n\nTool Results:\n{combined_output}"),
            ]
        )
        calls += 1
        return _extract_text(summary_msg), calls
    except Exception as exc:
        print(f"[MCP Agent] Summary error: {exc}", file=sys.stderr)
        return combined_output, calls


def generate_chat_title(first_message: str) -> str:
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
# 1. Memory Node (No MCP Tools)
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
                        "   - Do NOT store transient, one-time trip details.\n"
                        "   - Compare against EXISTING LTM MEMORIES. Set is_new=true ONLY if genuinely new.\n"
                        "   - If the user changed an existing preference, set replaces_key to the old memory's key.\n"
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
# 2. Flight Agent (ONLY kiwi_search-flight + aviationstack_get_flight_status)
# =========================

def flight_agent(state: TravelState) -> dict:
    today = datetime.date.today()
    default_depart = (today + datetime.timedelta(days=14)).strftime("%d/%m/%Y")
    query = state.get("resolved_query") or state["user_query"]
    home_airport = state.get("inferred_home_airport") or "AMD"

    flight_tools = get_server_tools(
        "kiwi",
        "aviationstack",
        allow_names={
            "kiwi_search-flight",
            "aviationstack_get_flight_status",
        },
    )

    system_prompt = (
        f"You are a Flight Research Agent. Today is {today.isoformat()}.\n"
        f"Call `kiwi_search-flight` (default origin: {home_airport}, default date: {default_depart}) "
        "to find top 3-4 flight options with prices, duration, and booking links. "
        "Only call `aviationstack_get_flight_status` if the user asks for live status of a specific flight."
    )

    text, calls = _run_mcp_agent(
        system_prompt=system_prompt,
        user_prompt=f"Find flights for: {query}",
        tools=flight_tools,
        llm=fast_llm,
    )

    if not text:
        text = fallback_search_flights(query, limit=4, default_origin_iata=home_airport)

    return {
        "flight_results": text[:2800],
        "llm_calls": state.get("llm_calls", 0) + calls,
    }


# =========================
# 3. Hotel Agent (ONLY trivago_trivago-accommodation-search + tavily_tavily_search)
# =========================

def hotel_agent(state: TravelState) -> dict:
    today = datetime.date.today()
    default_checkin = (today + datetime.timedelta(days=14)).isoformat()
    default_checkout = (today + datetime.timedelta(days=18)).isoformat()
    query = state.get("resolved_query") or state["user_query"]
    ltm = _format_ltm_block(state.get("ltm_memories", []))

    hotel_tools = get_server_tools(
        "trivago",
        "tavily",
        allow_names={
            "trivago_trivago-accommodation-search",
            "tavily_tavily_search",
        },
    )

    system_prompt = (
        f"You are a Hotel & Local Stay Research Agent. Today is {today.isoformat()}.\n"
        f"Use `trivago_trivago-accommodation-search` (default dates {default_checkin} to {default_checkout}) "
        "for live hotel rates and/or `tavily_tavily_search` for neighborhood tips and budget-matched stays.\n"
        "Return a concise summary of 3-5 matching hotels (name, area, approximate nightly price, rating, why it fits)."
    )

    text, calls = _run_mcp_agent(
        system_prompt=system_prompt,
        user_prompt=f"Trip request: {query}\nUser preferences (LTM):\n{ltm}",
        tools=hotel_tools,
        llm=fast_llm,
    )

    if not text:
        text = fallback_tavily_search(f"Best hotels for {query}", max_results=4)

    return {
        "hotel_results": text[:2800],
        "llm_calls": state.get("llm_calls", 0) + calls,
    }


# =========================
# 4. Weather Agent (ONLY travel_utils_get_weather_forecast)
# =========================

def weather_agent(state: TravelState) -> dict:
    today = datetime.date.today()
    query = state.get("resolved_query") or state["user_query"]

    weather_tools = get_server_tools(
        "travel_utils",
        allow_names={"travel_utils_get_weather_forecast"},
    )

    system_prompt = (
        f"Today is {today.isoformat()}. Extract the destination city from the trip request and call "
        "`travel_utils_get_weather_forecast` (default 5 days, max 16)."
    )

    text, calls = _run_mcp_agent(
        system_prompt=system_prompt,
        user_prompt=f"Weather for: {query}",
        tools=weather_tools,
        llm=fast_llm,
        summarize=False,  # Open-Meteo output is already clean bullet text
    )

    return {
        "weather_results": (text or "Weather forecast unavailable.")[:1500],
        "llm_calls": state.get("llm_calls", 0) + calls,
    }


# =========================
# 5. Itinerary Agent (ONLY travel_utils_convert_currency + travel_utils_get_route_distance)
# =========================

def itinerary_agent(state: TravelState) -> dict:
    stm_context = _build_stm_context(state, exclude_latest=True, max_tokens=STM_MAX_TOKENS)
    ltm_block = _format_ltm_block(state.get("ltm_memories", []))

    planner_tools = get_server_tools(
        "travel_utils",
        allow_names={
            "travel_utils_convert_currency",
            "travel_utils_get_route_distance",
        },
    )

    system_prompt = (
        "You are an expert travel itinerary planner.\n"
        "You may optionally call `travel_utils_convert_currency` (to convert foreign prices into INR) "
        "or `travel_utils_get_route_distance` (to check travel times between stops) if helpful, "
        "then produce a realistic, weather-aware, day-by-day draft itinerary."
    )

    user_prompt = f"""
User Request:
{state['user_query']}

Resolved Trip Context:
{state.get('resolved_query') or state['user_query']}

Known User Long-Term Memory (apply naturally):
{ltm_block}

Thread Short-Term Memory (Summary + Recent Turns):
{stm_context}

Flight Research:
{state['flight_results']}

Hotel Research:
{state['hotel_results']}

Weather Forecast:
{state['weather_results']}
"""

    text, calls = _run_mcp_agent(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        tools=planner_tools,
        llm=fast_llm,
    )

    if not text:
        response = fast_llm.invoke(
            [
                SystemMessage(content="You are an expert travel itinerary planner."),
                HumanMessage(content=user_prompt),
            ]
        )
        text = _extract_text(response)
        calls += 1

    return {
        "itinerary": text,
        "llm_calls": state.get("llm_calls", 0) + calls,
    }


# =========================
# 6. Final Response Agent (No MCP Tools — Gemini 4 Hydrogen)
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

Flight Research:
{state['flight_results']}

Hotel Research:
{state['hotel_results']}

Weather Forecast:
{state['weather_results']}

Draft Itinerary:
{state['itinerary']}

Format the final answer clearly in Markdown using these sections (adapt gracefully if the user only asked a focused follow-up):
1. Trip Summary
2. Flight Information
3. Hotel Suggestions
4. Weather & Packing Tips
5. Day-by-Day Itinerary
6. Estimated Budget
7. Final Recommendations
"""
    response = main_llm.invoke(
        [
            SystemMessage(content="You are a professional, personalized AI travel planning assistant."),
            HumanMessage(content=final_prompt),
        ]
    )
    clean_answer = _extract_text(response)
    return {
        "messages": [AIMessage(content=clean_answer)],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }


# =========================
# 7. STM Rolling Summarization Node (No MCP Tools)
# =========================

def should_summarize(state: TravelState) -> bool:
    total = len(state.get("messages", []))
    already_summarized = state.get("summarized_count", 0)
    return (total - already_summarized) > STM_KEEP_LAST


def summarize_stm_node(state: TravelState) -> dict:
    all_messages = state.get("messages", [])
    already_summarized = min(state.get("summarized_count", 0), len(all_messages))
    cutoff = max(already_summarized, len(all_messages) - STM_KEEP_LAST)
    chunk_to_summarize = all_messages[already_summarized:cutoff]

    if not chunk_to_summarize:
        return {}

    existing_summary = (state.get("stm_summary") or "").strip()
    formatted_chunk = "\n".join(
        f"{'User' if isinstance(m, HumanMessage) else 'Assistant'}: {_extract_text(m)[:900]}"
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
        updated_summary = _extract_text(response)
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
builder.add_node("weather_agent", weather_agent)
builder.add_node("itinerary_agent", itinerary_agent)
builder.add_node("final_agent", final_agent)
builder.add_node("summarize_stm", summarize_stm_node)

builder.add_edge(START, "memory_node")
builder.add_edge("memory_node", "flight_agent")
builder.add_edge("flight_agent", "hotel_agent")
builder.add_edge("hotel_agent", "weather_agent")
builder.add_edge("weather_agent", "itinerary_agent")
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
    state = travel_graph.get_state(config={"configurable": {"thread_id": thread_id}})
    messages = state.values.get("messages", []) if state and state.values else []
    history = []
    for msg in messages:
        text = _extract_text(msg)
        if isinstance(msg, HumanMessage):
            history.append({"role": "user", "content": text})
        elif isinstance(msg, AIMessage) and text:
            history.append({"role": "assistant", "content": text})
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

    # Never pass stm_summary or summarized_count so PostgresSaver preserves them across turns
    result = travel_graph.invoke(
        {
            "messages": [HumanMessage(content=user_input)],
            "user_query": user_input,
            "resolved_query": user_input,
            "flight_results": "",
            "hotel_results": "",
            "weather_results": "",
            "itinerary": "",
            "llm_calls": 0,
        },
        config=config,
        context=TravelContext(user_id=user_id),
    )

    thread_meta = upsert_thread(thread_id=thread_id, title=new_title, user_id=user_id)
    final_answer = _extract_text(result["messages"][-1])

    return {
        "thread_id": thread_id,
        "title": thread_meta["title"],
        "answer": final_answer,
        "llm_calls": result.get("llm_calls", 0),
    }