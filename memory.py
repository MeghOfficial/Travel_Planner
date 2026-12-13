"""
database.py
-----------
Central database/memory layer for the trip-planning agent.
Sets up Neon Postgres connection pool plus LangGraph short-term (STM)
and long-term (LTM) memory, sidebar thread metadata, and the
Tri-Memory (semantic/episodic/procedural) buckets.
"""

import atexit
import os
import uuid

import certifi
from dotenv import load_dotenv
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.store.postgres import PostgresStore
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

# Load .env and ensure TLS certs are found in all environments
load_dotenv()

os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

# Silent single-user identity (no dots allowed in LangGraph namespace labels)
DEFAULT_USER_ID = os.getenv("DEFAULT_USER_ID", "primary_user").replace(".", "_")
MAX_LTM_MEMORIES = int(os.getenv("MAX_LTM_MEMORIES", "20"))


def get_database_url() -> str:
    """Read DATABASE_URL from env and force sslmode=require if missing."""
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        raise ValueError("DATABASE_URL is missing in your .env file.")

    if "sslmode=" not in database_url:
        separator = "&" if "?" in database_url else "?"
        database_url = f"{database_url}{separator}sslmode=require"

    return database_url


DATABASE_URL = get_database_url()

# Shared Postgres connection pool (small size for free-tier Neon)
pool = ConnectionPool(
    conninfo=DATABASE_URL,
    min_size=1,
    max_size=5,
    max_idle=120,
    check=ConnectionPool.check_connection,
    kwargs={
        "autocommit": True,
        "prepare_threshold": 0,
        "row_factory": dict_row,
    },
    open=True,
)
atexit.register(pool.close)

# Short-Term Memory & Full Thread History (per thread_id in Neon Postgres)
checkpointer = PostgresSaver(pool)

# Long-Term Memory (silent, flexible atomic facts across all threads)
store = PostgresStore(pool)

_initialized = False


def setup_memory() -> None:
    """Create STM checkpointer, LTM store, and sidebar thread tables in Neon Postgres."""
    global _initialized
    if not _initialized:
        checkpointer.setup()
        store.setup()
        with pool.connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chat_threads (
                    thread_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    title TEXT NOT NULL DEFAULT 'New Trip',
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_chat_threads_user_updated
                ON chat_threads (user_id, updated_at DESC)
                """
            )
        _initialized = True


# =========================
# Silent Flexible LTM Helpers (Capped at MAX_LTM_MEMORIES)
# =========================

def _ltm_namespace(user_id: str = DEFAULT_USER_ID) -> tuple[str, str, str]:
    """Build the PostgresStore namespace tuple for a user's LTM items."""
    safe_user = (user_id or DEFAULT_USER_ID).replace(".", "_")
    return ("user", safe_user, "details")


def get_user_memory_items(user_id: str = DEFAULT_USER_ID) -> list[dict]:
    """Return all LTM items ordered oldest-first with their keys and text."""
    ns = _ltm_namespace(user_id)
    items = list(store.search(ns, limit=100))
    items.sort(key=lambda it: getattr(it, "updated_at", None) or getattr(it, "created_at", ""))
    result = []
    for it in items:
        text = (it.value or {}).get("data", "").strip()
        if text:
            result.append({"key": it.key, "data": text})
    return result


def get_user_memories(user_id: str = DEFAULT_USER_ID) -> list[str]:
    """Return plain-English LTM facts for this user."""
    return [item["data"] for item in get_user_memory_items(user_id)]


def update_user_memories(
    new_memories: list[str],
    delete_keys: list[str] | None = None,
    user_id: str = DEFAULT_USER_ID,
    max_memories: int = MAX_LTM_MEMORIES,
) -> list[str]:
    """
    Remove outdated/replaced facts, add new facts, and enforce the LTM cap
    by pruning the oldest memories if total count exceeds max_memories.
    """
    ns = _ltm_namespace(user_id)

    # Step 1: delete replaced/outdated facts
    for key in delete_keys or []:
        if key:
            try:
                store.delete(ns, key)
            except Exception:
                pass

    # Step 2: insert new facts with unique keys
    for text in new_memories:
        cleaned = text.strip()
        if cleaned:
            store.put(ns, str(uuid.uuid4()), {"data": cleaned})

    # Step 3: enforce hard memory limit (oldest memories pruned first)
    all_items = get_user_memory_items(user_id)
    if len(all_items) > max_memories:
        overflow = len(all_items) - max_memories
        for old_item in all_items[:overflow]:
            try:
                store.delete(ns, old_item["key"])
            except Exception:
                pass
        all_items = all_items[overflow:]

    return [item["data"] for item in all_items]


# =========================
# Sidebar Thread Metadata & STM Deletion
# =========================

def get_thread(thread_id: str) -> dict | None:
    """Fetch a single sidebar thread row by thread_id."""
    with pool.connection() as conn:
        row = conn.execute(
            """
            SELECT thread_id, user_id, title, updated_at
            FROM chat_threads
            WHERE thread_id = %s
            """,
            (thread_id,),
        ).fetchone()
    return dict(row) if row else None


def upsert_thread(
    thread_id: str,
    title: str | None = None,
    user_id: str = DEFAULT_USER_ID,
) -> dict:
    """Insert or update a sidebar thread row, refreshing its timestamp."""
    with pool.connection() as conn:
        if title:
            row = conn.execute(
                """
                INSERT INTO chat_threads (thread_id, user_id, title, updated_at)
                VALUES (%s, %s, %s, NOW())
                ON CONFLICT (thread_id) DO UPDATE
                SET title = EXCLUDED.title,
                    updated_at = NOW()
                RETURNING thread_id, user_id, title, updated_at
                """,
                (thread_id, user_id, title),
            ).fetchone()
        else:
            row = conn.execute(
                """
                INSERT INTO chat_threads (thread_id, user_id, title, updated_at)
                VALUES (%s, %s, 'New Trip', NOW())
                ON CONFLICT (thread_id) DO UPDATE
                SET updated_at = NOW()
                RETURNING thread_id, user_id, title, updated_at
                """,
                (thread_id, user_id),
            ).fetchone()
    return {
        "thread_id": row["thread_id"],
        "user_id": row["user_id"],
        "title": row["title"],
        "updated_at": row["updated_at"].isoformat(),
    }


def list_user_threads(user_id: str = DEFAULT_USER_ID) -> list[dict]:
    """Return all sidebar threads for a user, most recently updated first."""
    with pool.connection() as conn:
        rows = conn.execute(
            """
            SELECT thread_id, user_id, title, updated_at
            FROM chat_threads
            WHERE user_id = %s
            ORDER BY updated_at DESC
            """,
            (user_id,),
        ).fetchall()
    return [
        {
            "thread_id": r["thread_id"],
            "user_id": r["user_id"],
            "title": r["title"],
            "updated_at": r["updated_at"].isoformat(),
        }
        for r in rows
    ]


def delete_thread_data(thread_id: str) -> None:
    """Delete a thread's STM checkpoints and sidebar entry (keeps LTM intact)."""
    # Try the official checkpointer delete first, fall back to raw SQL
    try:
        checkpointer.delete_thread(thread_id)
    except Exception:
        with pool.connection() as conn:
            for table in ("checkpoint_writes", "checkpoint_blobs", "checkpoints"):
                conn.execute(f"DELETE FROM {table} WHERE thread_id = %s", (thread_id,))

    with pool.connection() as conn:
        conn.execute("DELETE FROM chat_threads WHERE thread_id = %s", (thread_id,))
        
# =========================
# Tri-Memory (CoALA: Semantic, Episodic, Procedural)
# =========================

import datetime as _dt
import uuid as _uuid

# Hard caps per memory bucket so the agent never over-remembers
MEMORY_BUCKET_CAPS = {
    "semantic": 15,
    "episodic": 10,
    "procedural": 10,
}


def _safe_ns_label(label: str) -> str:
    """Ensure PostgresStore namespace labels are non-empty and never contain dots."""
    cleaned = (label or DEFAULT_USER_ID).strip().replace(".", "_")
    return cleaned or "default_user"


def _tri_namespace(user_id: str, memory_type: str) -> tuple[str, str, str]:
    """Build the PostgresStore namespace for a specific Tri-Memory bucket."""
    if memory_type not in MEMORY_BUCKET_CAPS:
        raise ValueError(f"Unknown memory_type: {memory_type}")
    return ("tripmate", _safe_ns_label(user_id), memory_type)


def _extract_item_text(val: object) -> str:
    """Extract the plain text payload from a stored memory value."""
    if isinstance(val, dict):
        return str(val.get("data") or val.get("text") or "").strip()
    return str(val or "").strip()


def get_tri_memory_items(user_id: str = DEFAULT_USER_ID) -> dict[str, list[dict]]:
    """
    Fetch all 3 Tri-Memory buckets with keys + text.
    One-time fallback: if 'semantic' is empty, reads legacy get_user_memory_items()
    so previously saved facts are never lost.
    """
    result: dict[str, list[dict]] = {"semantic": [], "episodic": [], "procedural": []}

    # Load each bucket from its namespace
    for bucket, cap in MEMORY_BUCKET_CAPS.items():
        ns = _tri_namespace(user_id, bucket)
        try:
            items = list(store.search(ns, limit=cap + 10))
        except Exception:
            items = []

        # Sort oldest -> newest so caps prune oldest items cleanly
        items.sort(key=lambda it: getattr(it, "updated_at", None) or getattr(it, "created_at", None) or "")
        for it in items:
            text = _extract_item_text(it.value)
            if text:
                result[bucket].append({"key": it.key, "data": text})

    # Seamless bridge from v1/v2 flat LTM into Semantic Memory
    if not result["semantic"]:
        try:
            legacy_items = get_user_memory_items(user_id)
            for it in legacy_items:
                text = (it.get("data") or "").strip()
                if text:
                    key = it.get("key") or f"sem_{_uuid.uuid4().hex[:10]}"
                    store.put(_tri_namespace(user_id, "semantic"), key, {"data": text})
                    result["semantic"].append({"key": key, "data": text})
        except Exception:
            pass

    return result


def update_tri_memory_bucket(
    memory_type: str,
    new_entries: list[str] | None = None,
    delete_keys: list[str] | None = None,
    user_id: str = DEFAULT_USER_ID,
) -> list[str]:
    """Add, update/replace, deduplicate, and cap items in one Tri-Memory bucket."""
    ns = _tri_namespace(user_id, memory_type)
    cap = MEMORY_BUCKET_CAPS[memory_type]

    # Step 1: remove explicitly deleted keys
    for key in (delete_keys or []):
        try:
            store.delete(ns, key)
        except Exception:
            pass

    # Step 2: add new entries, skipping duplicates (case-insensitive)
    existing = list(store.search(ns, limit=cap + 20))
    existing_lower = {_extract_item_text(it.value).lower() for it in existing}

    for entry in (new_entries or []):
        clean = (entry or "").strip()
        if not clean or clean.lower() in existing_lower:
            continue
        key = f"{memory_type[:3]}_{_uuid.uuid4().hex[:10]}"
        store.put(
            ns,
            key,
            {"data": clean, "updated_at": _dt.datetime.now(_dt.timezone.utc).isoformat()},
        )
        existing_lower.add(clean.lower())

    # Step 3: enforce per-bucket cap (prune oldest first)
    updated = list(store.search(ns, limit=cap + 30))
    updated.sort(key=lambda it: getattr(it, "updated_at", None) or getattr(it, "created_at", None) or "")
    while len(updated) > cap:
        oldest = updated.pop(0)
        try:
            store.delete(ns, oldest.key)
        except Exception:
            pass

    return [_extract_item_text(it.value) for it in updated if _extract_item_text(it.value)]


def upsert_trip_episode(
    thread_id: str,
    episode_summary: str,
    user_id: str = DEFAULT_USER_ID,
) -> list[str]:
    """
    Deterministically record or refresh a planned trip episode keyed by thread_id
    so follow-up edits in the same trip chat update the single episode cleanly.
    """
    clean = (episode_summary or "").strip()
    if not clean:
        return [it["data"] for it in get_tri_memory_items(user_id)["episodic"]]

    # One episode per thread_id, overwritten on each follow-up edit
    ns = _tri_namespace(user_id, "episodic")
    key = f"trip_{_safe_ns_label(thread_id)}"
    store.put(
        ns,
        key,
        {"data": clean, "updated_at": _dt.datetime.now(_dt.timezone.utc).isoformat()},
    )
    return update_tri_memory_bucket("episodic", user_id=user_id)