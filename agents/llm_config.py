"""
agents/llm_config.py
--------------------
Single Responsibility: Load environment variables, SSL certificates,
and create the shared Gemini LLM clients used across all agents.
"""

import os
import certifi
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

# Ensure HTTPS requests (Gemini, Neon Postgres, remote MCPs) trust system SSL certs
os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

# --- API key (fail fast at import time if missing) ------------------------
GEMINI_API_KEY = (
    os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
).strip()
if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY is missing. Please add it to your .env file.")

# --- Model names (easy to swap from .env without touching Python code) ----
FAST_MODEL = os.getenv("GEMINI_FAST_MODEL", "gemini-3.5-flash-lite")
MAIN_MODEL = os.getenv("GEMINI_MAIN_MODEL", "gemini-4-hydrogen")

# --- Short-Term Memory (STM) limits --------------------------------------
# Keep latest N messages verbatim, summarize older ones
STM_KEEP_LAST = int(os.getenv("STM_KEEP_LAST", "4"))
STM_MAX_TOKENS = int(os.getenv("STM_MAX_TOKENS", "1800"))

# --- Shared LLM client: fast/cheap model ---------------------------------
# Used for guardrails, memory, routing, and specialist tool calls
fast_llm = ChatGoogleGenerativeAI(
    model=FAST_MODEL,
    api_key=GEMINI_API_KEY,
    thinking_level="minimal",
    max_retries=3,
)

# --- Shared LLM client: stronger writer model ----------------------------
# Used for final user-facing travel plans.
# Note: Do NOT pass temperature/top_p/top_k to Gemini 4 Hydrogen (fixed defaults)
main_llm = ChatGoogleGenerativeAI(
    model=MAIN_MODEL,
    api_key=GEMINI_API_KEY,
    thinking_level="low",
    max_retries=3,
)