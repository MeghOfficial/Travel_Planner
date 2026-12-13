"""
backend.py — TripMate AI Graph Orchestrator & SSE Streamer
==========================================================
Single Responsibility:
  1. Wire all modular agent nodes from `agents/` into one LangGraph StateGraph.
  2. Define the routing rules (Guardrails -> Tri-Memory -> Supervisor ->
     Wave 1 Parallel -> Wave 2 Parallel -> Deterministic Feasibility Critic ->
     Final Writer -> Output Guardrail -> Rolling STM Summarizer).
  3. Expose clean entrypoints (`run_travel_agent`, `stream_travel_agent`,
     `get_thread_messages`) for FastAPI (`app.py`).
"""

import sys
import uuid

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, StateGraph

from agents import (
    TravelContext,
    TravelState,
    WAVE1_AGENTS,
    WAVE2_AGENTS,
    blocked_response_node,
    budget_agent,
    extract_chunk_text,
    extract_text,
    feasibility_critic_node,
    final_agent,
    flight_agent,
    generate_chat_title,
    hotel_agent,
    input_guardrail_node,
    itinerary_agent,
    memory_node,
    output_guardrail_node,
    planning_router_node,
    route_after_critic,
    should_summarize,
    summarize_stm_node,
    supervisor_node,
    weather_agent,
)
from memory import (
    DEFAULT_USER_ID,
    checkpointer,
    get_thread,
    setup_memory,
    store,
    upsert_thread,
)
from retry_utils import retry_call


# =====================================================================
# 1. Graph Routing Functions (Decide Which Node(s) Run Next)
# =====================================================================

def route_after_input_guardrail(state: TravelState) -> str:
    """Stop early if the message is unsafe or off-topic; otherwise load memory."""
    return "blocked_response" if state.get("blocked") else "memory_node"


def route_wave_1(state: TravelState) -> list[str] | str:
    """Launch only the Wave 1 research agents chosen by Supervisor in parallel."""
    selected = state.get("selected_agents") or []
    wave1 = [agent for agent in WAVE1_AGENTS if agent in selected]
    return wave1 if wave1 else "planning_router"


def route_wave_2(state: TravelState) -> list[str] | str:
    """
    Launch Wave 2 planning agents in parallel.
    Special case: if Feasibility Critic looped back through `hotel_agent` due to
    a budget overrun, guarantee `budget_agent` re-runs to re-price the cheaper stay.
    """
    selected = state.get("selected_agents") or []

    # Re-optimization pass: only re-run the specific agents the critic flagged
    if not state.get("critic_passed", True):
        targets = state.get("critic_targets") or []
        reopt_wave2: list[str] = []
        if "budget_agent" in selected or "hotel_agent" in targets:
            reopt_wave2.append("budget_agent")
        if "itinerary_agent" in selected or "itinerary_agent" in targets:
            reopt_wave2.append("itinerary_agent")
        return reopt_wave2 if reopt_wave2 else "final_agent"

    # Normal pass: run all selected Wave 2 agents in parallel
    wave2 = [agent for agent in WAVE2_AGENTS if agent in selected]
    return wave2 if wave2 else "final_agent"


def route_after_output_guardrail(state: TravelState) -> str:
    """
    After Output Guardrail:
      - Failed grounding check -> retry `final_agent` (max 1 retry)
      - Passed & long chat     -> compress old turns in `summarize_stm`
      - Passed & short chat    -> finish (`END`)
    """
    if not state.get("output_passed", True):
        return "final_agent"
    return "summarize_stm" if should_summarize(state) else END


# =====================================================================
# 2. Build & Compile the Multi-Agent Graph
# =====================================================================

# Initialize Neon PostgreSQL tables (retry once in case free-tier DB was sleeping)
retry_call(setup_memory, retries=2, base_delay=1.5, label="neon:setup_memory")

builder = StateGraph(TravelState, context_schema=TravelContext)

# Register all nodes
builder.add_node("input_guardrail", input_guardrail_node)
builder.add_node("blocked_response", blocked_response_node)
builder.add_node("memory_node", memory_node)
builder.add_node("supervisor", supervisor_node)

# Wave 1 research specialists (parallel)
builder.add_node("flight_agent", flight_agent)
builder.add_node("hotel_agent", hotel_agent)
builder.add_node("weather_agent", weather_agent)

# Deferred join waits for all active Wave 1 nodes before starting Wave 2
builder.add_node("planning_router", planning_router_node, defer=True)

# Wave 2 planning specialists (parallel)
builder.add_node("budget_agent", budget_agent)
builder.add_node("itinerary_agent", itinerary_agent)

# Deterministic Evaluator-Optimizer Critic (0 LLM calls)
builder.add_node("feasibility_critic", feasibility_critic_node)

# Final writer, Output Guardrail, and Rolling STM Summarizer
builder.add_node("final_agent", final_agent)
builder.add_node("output_guardrail", output_guardrail_node)
builder.add_node("summarize_stm", summarize_stm_node)

# Wire Guardrail -> Memory -> Supervisor
builder.add_edge(START, "input_guardrail")
builder.add_conditional_edges(
    "input_guardrail",
    route_after_input_guardrail,
    {
        "blocked_response": "blocked_response",
        "memory_node": "memory_node",
    },
)
builder.add_edge("blocked_response", END)
builder.add_edge("memory_node", "supervisor")

# Wire Wave 1 Parallel Fan-Out -> Deferred Join
builder.add_conditional_edges(
    "supervisor",
    route_wave_1,
    {
        "flight_agent": "flight_agent",
        "hotel_agent": "hotel_agent",
        "weather_agent": "weather_agent",
        "planning_router": "planning_router",
    },
)
builder.add_edge("flight_agent", "planning_router")
builder.add_edge("hotel_agent", "planning_router")
builder.add_edge("weather_agent", "planning_router")

# Wire Wave 2 Parallel Fan-Out -> Deterministic Feasibility Critic
builder.add_conditional_edges(
    "planning_router",
    route_wave_2,
    {
        "budget_agent": "budget_agent",
        "itinerary_agent": "itinerary_agent",
        "final_agent": "final_agent",
    },
)
builder.add_edge("budget_agent", "feasibility_critic")
builder.add_edge("itinerary_agent", "feasibility_critic")

# Wire Critic Optimization Loop (max 1 loop back to hotel_agent or itinerary_agent)
builder.add_conditional_edges(
    "feasibility_critic",
    route_after_critic,
    {
        "hotel_agent": "hotel_agent",
        "itinerary_agent": "itinerary_agent",
        "final_agent": "final_agent",
    },
)

# Wire Final Synthesis -> Output Guardrail -> STM Summarizer -> END
builder.add_edge("final_agent", "output_guardrail")
builder.add_conditional_edges(
    "output_guardrail",
    route_after_output_guardrail,
    {
        "final_agent": "final_agent",
        "summarize_stm": "summarize_stm",
        END: END,
    },
)
builder.add_edge("summarize_stm", END)

travel_graph = builder.compile(checkpointer=checkpointer, store=store)


# =====================================================================
# 3. Shared Per-Turn State Builder & History Reader
# =====================================================================

def _build_turn_input(thread_id: str, user_input: str) -> dict:
    """
    Reset per-turn control flags at the start of every message while keeping
    saved STM summaries and prior specialist research intact for follow-ups.
    """
    return {
        "thread_id": thread_id,
        "messages": [HumanMessage(content=user_input)],
        "user_query": user_input,
        "resolved_query": user_input,
        "blocked": False,
        "block_message": "",
        "selected_agents": [],
        "critic_passed": True,
        "critic_retries": 0,
        "critic_feedback": "",
        "critic_targets": [],
        "draft_answer": "",
        "output_passed": False,
        "output_retries": 0,
        "output_feedback": "",
        "llm_calls": -1,               # Reducer resets per-turn LLM counter to 0
        "agent_trace": ["__RESET__"],  # Reducer resets per-turn trace list to []
    }


def get_thread_messages(thread_id: str) -> list[dict]:
    """Load full chat history for a thread directly from the Neon Postgres checkpointer."""
    state = retry_call(
        travel_graph.get_state,
        config={"configurable": {"thread_id": thread_id}},
        retries=1,
        label="neon:get_thread_messages",
    )
    messages = state.values.get("messages", []) if state and state.values else []

    # Convert internal message objects into plain {role, content} dicts
    history = []
    for msg in messages:
        text = extract_text(msg)
        if isinstance(msg, HumanMessage):
            history.append({"role": "user", "content": text})
        elif isinstance(msg, AIMessage) and text:
            history.append({"role": "assistant", "content": text})
    return history


# =====================================================================
# 4. Synchronous Entrypoint (Used by Tests & Non-Streaming API Route)
# =====================================================================

def run_travel_agent(
    user_input: str,
    thread_id: str | None = None,
    user_id: str = DEFAULT_USER_ID,
) -> dict:
    """Execute one full user turn synchronously and return the final answer + trace."""
    # Create a fresh thread id if this is a new conversation
    if not thread_id:
        thread_id = f"trip_{uuid.uuid4().hex[:12]}"

    # Auto-generate a sidebar title for brand-new threads
    existing_thread = retry_call(get_thread, thread_id, retries=1, label="neon:get_thread")
    new_title = None
    if not existing_thread or existing_thread.get("title") == "New Trip":
        new_title = generate_chat_title(user_input)

    # Run the full graph synchronously
    config = {"configurable": {"thread_id": thread_id}}
    result = travel_graph.invoke(
        _build_turn_input(thread_id, user_input),
        config=config,
        context=TravelContext(user_id=user_id),
    )

    # Persist the thread metadata and return the final answer
    thread_meta = retry_call(
        upsert_thread,
        thread_id=thread_id,
        title=new_title,
        user_id=user_id,
        retries=1,
        label="neon:upsert_thread",
    )
    final_answer = extract_text(result["messages"][-1])

    print(
        f"[TripMate] Thread={thread_id} | Selected={result.get('selected_agents')} "
        f"| Trace={result.get('agent_trace')} | LLM calls={result.get('llm_calls')}"
    )

    return {
        "thread_id": thread_id,
        "title": thread_meta["title"],
        "answer": final_answer,
        "llm_calls": result.get("llm_calls", 0),
        "selected_agents": result.get("selected_agents", []),
        "trace": result.get("agent_trace", []),
    }


# =====================================================================
# 5. Live SSE Streaming Entrypoint (Used by FastAPI /api/travel/stream)
# =====================================================================

# Human-readable labels shown when each node completes
NODE_DONE_LABELS = {
    "flight_agent": "Flight options fetched (Kiwi / AviationStack)",
    "hotel_agent": "Hotels & stays researched (trivago / Tavily)",
    "weather_agent": "Weather forecast fetched (Open-Meteo)",
    "budget_agent": "Budget & currency conversion completed",
    "itinerary_agent": "Day-by-day itinerary & routes planned",
}

# Short display names for the progress UI
AGENT_SHORT_NAMES = {
    "flight_agent": "Flights",
    "hotel_agent": "Hotels",
    "weather_agent": "Weather",
    "budget_agent": "Budget",
    "itinerary_agent": "Itinerary",
}


def stream_travel_agent(
    user_input: str,
    thread_id: str | None = None,
    user_id: str = DEFAULT_USER_ID,
):
    """
    Generator yielding structured SSE event dicts for the live progress card & Markdown stream:
      - {"type": "status", "message": "..."}       -> active spinner line
      - {"type": "step_done", "message": "..."}    -> completed green checkmark line
      - {"type": "token", "content": "..."}        -> streamed final answer token
      - {"type": "reset_stream", "message": "..."} -> clears draft on Output Guardrail retry
      - {"type": "done", ...}                      -> final authoritative payload
      - {"type": "error", "message": "..."}        -> clean error recovery
    """
    # Create a fresh thread id if this is a new conversation
    if not thread_id:
        thread_id = f"trip_{uuid.uuid4().hex[:12]}"

    config = {"configurable": {"thread_id": thread_id}}
    selected_agents: list[str] = []
    completed_wave2: set[str] = set()
    trace: list[str] = []
    final_answer = ""
    was_blocked = False

    yield {"type": "status", "message": "Input Guardrail validating request..."}

    try:
        # Stream both node updates and live token chunks from the graph
        stream_iter = travel_graph.stream(
            _build_turn_input(thread_id, user_input),
            config=config,
            context=TravelContext(user_id=user_id),
            stream_mode=["updates", "messages"],
        )

        for mode, payload in stream_iter:
            # 1) Stream final answer tokens live from `final_agent` only
            if mode == "messages":
                chunk, metadata = payload
                if metadata.get("langgraph_node") == "final_agent":
                    token_text = extract_chunk_text(chunk)
                    if token_text:
                        yield {"type": "token", "content": token_text}
                continue

            # 2) Emit clean progress updates as each agent finishes
            if mode != "updates" or not isinstance(payload, dict):
                continue

            for node_name, update in payload.items():
                if not isinstance(update, dict):
                    continue

                # Accumulate trace entries emitted by any node
                if update.get("agent_trace"):
                    trace.extend(update["agent_trace"])

                # --- Input Guardrail verdict ---
                if node_name == "input_guardrail":
                    if update.get("blocked"):
                        was_blocked = True
                        yield {
                            "type": "step_done",
                            "message": "Input Guardrail redirected off-topic/unsafe request",
                        }
                    else:
                        yield {"type": "step_done", "message": "Request verified by Input Guardrail"}
                        yield {"type": "status", "message": "Loading Tri-Memory & chat context..."}

                # --- Blocked path: capture the friendly refusal as final answer ---
                elif node_name == "blocked_response":
                    msgs = update.get("messages") or []
                    if msgs:
                        final_answer = extract_text(msgs[-1])

                # --- Memory node finished loading Tri-Memory ---
                elif node_name == "memory_node":
                    s_n = len(update.get("semantic_memories") or [])
                    e_n = len(update.get("episodic_memories") or [])
                    p_n = len(update.get("procedural_rules") or [])
                    yield {
                        "type": "step_done",
                        "message": f"Tri-Memory loaded ({s_n} facts · {e_n} past trips · {p_n} rules)",
                    }
                    yield {"type": "status", "message": "Supervisor analyzing query & selecting agents..."}

                # --- Supervisor picked which agents to run ---
                elif node_name == "supervisor":
                    selected_agents = update.get("selected_agents") or []
                    reasoning = (update.get("supervisor_reasoning") or "").strip()
                    if selected_agents:
                        names = ", ".join(AGENT_SHORT_NAMES.get(a, a) for a in selected_agents)
                        yield {"type": "step_done", "message": f"Supervisor selected: {names}"}
                        if reasoning:
                            yield {"type": "step_done", "message": f"Plan: {reasoning}"}

                        # Announce which wave is about to start
                        wave1 = [a for a in WAVE1_AGENTS if a in selected_agents]
                        wave2 = [a for a in WAVE2_AGENTS if a in selected_agents]
                        if wave1:
                            w1_names = ", ".join(AGENT_SHORT_NAMES[a] for a in wave1)
                            yield {"type": "status", "message": f"Researching in parallel: {w1_names}..."}
                        elif wave2:
                            w2_names = ", ".join(AGENT_SHORT_NAMES[a] for a in wave2)
                            yield {"type": "status", "message": f"Planning in parallel: {w2_names}..."}
                        else:
                            yield {"type": "status", "message": "Drafting your travel response..."}
                    else:
                        yield {
                            "type": "step_done",
                            "message": "Supervisor: answering directly from trip context",
                        }
                        yield {"type": "status", "message": "Drafting your travel response..."}

                # --- Wave 1 research agents completed ---
                elif node_name in WAVE1_AGENTS:
                    yield {"type": "step_done", "message": NODE_DONE_LABELS[node_name]}

                # --- Deferred join: announce Wave 2 startup ---
                elif node_name == "planning_router":
                    wave2 = [a for a in WAVE2_AGENTS if a in selected_agents]
                    if wave2:
                        w2_names = ", ".join(AGENT_SHORT_NAMES[a] for a in wave2)
                        yield {"type": "status", "message": f"Planning in parallel: {w2_names}..."}
                    else:
                        yield {"type": "status", "message": "Writing your personalized travel plan..."}

                # --- Wave 2 planning agents completed ---
                elif node_name in WAVE2_AGENTS:
                    completed_wave2.add(node_name)
                    yield {"type": "step_done", "message": NODE_DONE_LABELS[node_name]}

                    # Once all expected Wave 2 agents have finished, announce the critic
                    expected_wave2 = {a for a in WAVE2_AGENTS if a in selected_agents}
                    if expected_wave2 and expected_wave2.issubset(completed_wave2):
                        yield {
                            "type": "status",
                            "message": "Feasibility Critic checking budget & weather rules...",
                        }

                # --- Deterministic feasibility critic verdict ---
                elif node_name == "feasibility_critic":
                    if update.get("critic_passed", True):
                        yield {
                            "type": "step_done",
                            "message": "Feasibility Critic: Budget & weather checks passed (0 LLM calls)",
                        }
                        yield {"type": "status", "message": "Writing your personalized travel plan..."}
                    else:
                        targets = update.get("critic_targets") or []
                        t_names = ", ".join(AGENT_SHORT_NAMES.get(t, t) for t in targets)
                        completed_wave2.clear()
                        yield {
                            "type": "step_done",
                            "message": f"Feasibility Critic found constraint issue — re-optimizing {t_names}...",
                        }
                        yield {
                            "type": "status",
                            "message": f"Re-optimizing {t_names} to fit your constraints...",
                        }

                # --- Final writer produced a draft; guardrail will verify it ---
                elif node_name == "final_agent":
                    yield {"type": "status", "message": "Output Guardrail verifying prices & facts..."}

                # --- Output Guardrail verdict: pass, retry, or clear the streamed draft ---
                elif node_name == "output_guardrail":
                    if not update.get("output_passed", True):
                        yield {
                            "type": "reset_stream",
                            "message": "Output Guardrail caught an inconsistency — refining response...",
                        }
                    else:
                        msgs = update.get("messages") or []
                        if msgs:
                            final_answer = extract_text(msgs[-1])
                        yield {"type": "step_done", "message": "Response verified & grounded"}

        # Generate a concise sidebar title only for brand-new threads
        existing_thread = retry_call(get_thread, thread_id, retries=1, label="neon:get_thread")
        new_title = None
        if not existing_thread or existing_thread.get("title") == "New Trip":
            new_title = "Travel Assistant" if was_blocked else generate_chat_title(user_input)

        # Persist thread metadata before emitting the final event
        thread_meta = retry_call(
            upsert_thread,
            thread_id=thread_id,
            title=new_title,
            user_id=user_id,
            retries=1,
            label="neon:upsert_thread",
        )

        print(
            f"[TripMate Stream] Thread={thread_id} | Selected={selected_agents} | Trace={trace}"
        )

        yield {
            "type": "done",
            "thread_id": thread_id,
            "title": thread_meta["title"],
            "answer": final_answer,
            "selected_agents": selected_agents,
            "trace": trace,
        }

    except Exception as exc:
        # Catch any unexpected failure and surface it as a clean SSE error event
        print(f"[Stream Error] {exc}", file=sys.stderr)
        yield {"type": "error", "message": f"Travel planner error: {exc}"}