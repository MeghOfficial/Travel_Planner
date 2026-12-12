import os
import traceback
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from backend import get_thread_messages, run_travel_agent
from memory import DEFAULT_USER_ID, delete_thread_data, list_user_threads

BASE_DIR = Path(__file__).resolve().parent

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


class TravelRequest(BaseModel):
    message: str
    thread_id: str | None = None


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(request=request, name="index.html", context={})


@app.post("/api/travel")
async def travel_planner(request_data: TravelRequest):
    try:
        user_message = request_data.message.strip()
        if not user_message:
            return JSONResponse(
                status_code=400,
                content={"success": False, "error": "Message cannot be empty."},
            )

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
        print("ERROR:", e)
        traceback.print_exc()
        return JSONResponse(
            status_code=500,
            content={"success": False, "error": str(e)},
        )


@app.get("/api/threads")
async def get_threads():
    threads = await run_in_threadpool(list_user_threads, DEFAULT_USER_ID)
    return {"success": True, "threads": threads}


@app.get("/api/threads/{thread_id}/messages")
async def get_messages(thread_id: str):
    messages = await run_in_threadpool(get_thread_messages, thread_id.strip())
    return {"success": True, "thread_id": thread_id, "messages": messages}


@app.delete("/api/threads/{thread_id}")
async def remove_thread(thread_id: str):
    await run_in_threadpool(delete_thread_data, thread_id.strip())
    return {"success": True, "thread_id": thread_id}


@app.get("/health")
async def health_check():
    return {"status": "ok", "message": "TripMate AI API is running"}


@app.get("/favicon.ico")
async def favicon():
    return JSONResponse(content={})


if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host="127.0.0.1",
        port=int(os.getenv("PORT", 8000)),
        reload=True,
    )