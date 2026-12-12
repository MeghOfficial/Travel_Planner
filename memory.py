import atexit
import os
import uuid

import certifi
from dotenv import load_dotenv
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.store.postgres import PostgresStore
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

load_dotenv()

os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

# Silent single-user identity (no dots allowed in LangGraph namespace labels)
DEFAULT_USER_ID = os.getenv("DEFAULT_USER_ID", "primary_user").replace(".", "_")
MAX_LTM_MEMORIES = int(os.getenv("MAX_LTM_MEMORIES", "20"))


def get_database_url() -> str:
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        raise ValueError("DATABASE_URL is missing in your .env file.")

    if "sslmode=" not in database_url:
        separator = "&" if "?" in database_url else "?"
        database_url = f"{database_url}{separator}sslmode=require"

    return database_url


DATABASE_URL = get_database_url()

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

    for key in delete_keys or []:
        if key:
            try:
                store.delete(ns, key)
            except Exception:
                pass

    for text in new_memories:
        cleaned = text.strip()
        if cleaned:
            store.put(ns, str(uuid.uuid4()), {"data": cleaned})

    # Enforce hard memory limit (oldest memories pruned first)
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
    try:
        checkpointer.delete_thread(thread_id)
    except Exception:
        with pool.connection() as conn:
            for table in ("checkpoint_writes", "checkpoint_blobs", "checkpoints"):
                conn.execute(f"DELETE FROM {table} WHERE thread_id = %s", (thread_id,))

    with pool.connection() as conn:
        conn.execute("DELETE FROM chat_threads WHERE thread_id = %s", (thread_id,))