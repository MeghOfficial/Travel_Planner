"""
app.py — FastAPI Server for TripMate AI
---------------------------------------
Exposes REST and SSE endpoints for the multi-agent travel planner, sidebar
thread management, Tri-Memory inspection, and Google Calendar / Google Maps
itinerary exports. Delegates heavy work to backend.py via threadpool execution.
"""

import json
import os
import re
import traceback
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from agents.llm_config import fast_llm
from backend import get_thread_messages, run_travel_agent, stream_travel_agent
from exports import build_ics_file, build_map_routes_payload, extract_trip_schedule
from memory import (
    DEFAULT_USER_ID,
    delete_thread_data,
    get_tri_memory_items,
    list_user_threads,
)

BASE_DIR = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# App setup: FastAPI instance, static files, and Jinja2 templates
# ---------------------------------------------------------------------------

app = FastAPI(
    title="TripMate AI",
    description="Multi-Agent Travel Planner with STM (Summary + Trimming) & Silent LTM",
    version="2.1.0",
)

app.mount(
    "/static",
    StaticFiles(directory=str(BASE_DIR / "static")),
    name="static",
)

templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


# ---------------------------------------------------------------------------
# Request schemas
# ---------------------------------------------------------------------------

class TravelRequest(BaseModel):
    """Incoming chat/travel request body from the frontend."""

    message: str
    thread_id: str | None = None


# ---------------------------------------------------------------------------
# UI route
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    """Render the main chat UI."""
    return templates.TemplateResponse(request=request, name="index.html", context={})


# ---------------------------------------------------------------------------
# Tri-Memory inspection
# ---------------------------------------------------------------------------

@app.get("/api/memories")
def list_tri_memories():
    """Return the current semantic/episodic/procedural memory buckets."""
    return {"success": True, "memories": get_tri_memory_items()}


# ---------------------------------------------------------------------------
# Non-streaming chat endpoint
# ---------------------------------------------------------------------------

@app.post("/api/travel")
async def travel_planner(request_data: TravelRequest):
    """Run one full agent turn synchronously and return the final answer."""
    try:
        user_message = request_data.message.strip()
        if not user_message:
            return JSONResponse(
                status_code=400,
                content={"success": False, "error": "Message cannot be empty."},
            )

        # Offload blocking graph execution to a worker thread
        result = await run_in_threadpool(
            run_travel_agent,
            user_input=user_message,
            thread_id=request_data.thread_id,
            user_id=DEFAULT_USER_ID,
        )

        return JSONResponse(
            content={
                "success": True,
                "thread_id": result["thread_id"],
                "title": result["title"],
                "answer": result["answer"],
                "llm_calls": result["llm_calls"],
            }
        )

    except Exception as e:
        # Log full traceback server-side, return clean error to client
        print("ERROR:", e)
        traceback.print_exc()
        return JSONResponse(
            status_code=500,
            content={"success": False, "error": str(e)},
        )


# ---------------------------------------------------------------------------
# Streaming (SSE) chat endpoint
# ---------------------------------------------------------------------------

@app.post("/api/travel/stream")
def travel_chat_stream(payload: TravelRequest):
    """Stream progress events and answer tokens as Server-Sent Events."""
    user_message = (payload.message or "").strip()
    if not user_message:
        return StreamingResponse(
            iter([f"data: {json.dumps({'type': 'error', 'message': 'Message cannot be empty.'})}\n\n"]),
            media_type="text/event-stream",
        )

    def event_generator():
        """Wrap the agent's event dicts in SSE `data:` frames."""
        for event in stream_travel_agent(
            user_input=user_message,
            thread_id=payload.thread_id,
        ):
            yield f"data: {json.dumps(event)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # Disables reverse-proxy buffering on Render/Nginx
        },
    )


# ---------------------------------------------------------------------------
# Sidebar thread management
# ---------------------------------------------------------------------------

@app.get("/api/threads")
async def get_threads():
    """List all sidebar threads for the default user."""
    threads = await run_in_threadpool(list_user_threads, DEFAULT_USER_ID)
    return {"success": True, "threads": threads}


@app.get("/api/threads/{thread_id}/messages")
async def get_messages(thread_id: str):
    """Fetch full chat history for a given thread."""
    messages = await run_in_threadpool(get_thread_messages, thread_id.strip())
    return {"success": True, "thread_id": thread_id, "messages": messages}


@app.delete("/api/threads/{thread_id}")
async def remove_thread(thread_id: str):
    """Delete a thread's checkpoints and sidebar entry (LTM is preserved)."""
    await run_in_threadpool(delete_thread_data, thread_id.strip())
    return {"success": True, "thread_id": thread_id}


# ---------------------------------------------------------------------------
# Health & misc
# ---------------------------------------------------------------------------

@app.get("/health")
async def health_check():
    """Simple liveness probe."""
    return {"status": "ok", "message": "TripMate AI API is running"}


@app.get("/favicon.ico")
async def favicon():
    """Silence browser favicon requests without shipping a real icon."""
    return JSONResponse(content={})


# ---------------------------------------------------------------------------
# Export endpoints (.ics calendar + Google Maps routes)
# ---------------------------------------------------------------------------

class ExportRequest(BaseModel):
    """Body for calendar/map export requests."""

    content: str
    title: str | None = "TripMate Itinerary"


@app.post("/api/export/ics")
def export_calendar_ics(payload: ExportRequest):
    """Convert a Markdown itinerary into a downloadable .ics calendar file."""
    text = (payload.content or "").strip()
    if not text:
        return {"success": False, "error": "No itinerary content to export."}

    try:
        # Extract structured stops from the itinerary text via LLM
        schedule = extract_trip_schedule(fast_llm, text, payload.title or "TripMate Itinerary")
        if not schedule.stops:
            return {
                "success": False,
                "error": "No day-by-day itinerary stops were found in this message to add to a calendar.",
            }

        # Build the ICS and give the file a safe slug name
        ics_content = build_ics_file(schedule)
        safe_name = re.sub(r"[^a-zA-Z0-9_-]+", "-", (schedule.trip_title or "tripmate-trip")).strip("-").lower()
        filename = f"{safe_name or 'tripmate-trip'}.ics"

        return Response(
            content=ics_content,
            media_type="text/calendar; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )
    except Exception as exc:
        return {"success": False, "error": f"Calendar export failed: {exc}"}


@app.post("/api/export/maps")
def export_map_routes(payload: ExportRequest):
    """Convert a Markdown itinerary into per-day Google Maps route links."""
    text = (payload.content or "").strip()
    if not text:
        return {"success": False, "error": "No itinerary content to map."}

    try:
        # Reuse the same structured extractor as the .ics endpoint
        schedule = extract_trip_schedule(fast_llm, text, payload.title or "TripMate Itinerary")
        if not schedule.stops:
            return {
                "success": False,
                "error": "No day-by-day stops found in this message to build map routes.",
            }
        return {"success": True, "routes": build_map_routes_payload(schedule)}
    except Exception as exc:
        return {"success": False, "error": f"Map extraction failed: {exc}"}


# ---------------------------------------------------------------------------
# Local dev entrypoint
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", 8000)),
        reload=os.getenv("RELOAD", "true").lower() == "true",
    )