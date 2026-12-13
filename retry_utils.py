"""
retry_utils.py
--------------
Retries temporary external failures (API limits, network timeouts, DB wakeups)
while failing fast on real coding bugs or invalid credentials.
"""

import random
import sys
import time
from typing import Callable, TypeVar

T = TypeVar("T")

# ---------------------------------------------------------------------------
# Error classification tables
# ---------------------------------------------------------------------------

# Phrases that usually mean "temporary glitch — wait and retry"
RETRYABLE_KEYWORDS = (
    "429",
    "rate limit",
    "resource_exhausted",
    "quota",
    "500",
    "502",
    "503",
    "504",
    "overloaded",
    "temporarily unavailable",
    "service unavailable",
    "timeout",
    "timed out",
    "connection reset",
    "connection aborted",
    "connection closed",
    "server closed the connection",
    "ssl syscall error",
    "eof detected",
    "broken pipe",
    "network",
)

# Phrases that mean "permanent problem — retrying will never fix this"
NON_RETRYABLE_KEYWORDS = (
    "401",
    "403",
    "404",
    "invalid api key",
    "api_key_invalid",
    "permission denied",
    "authentication failed",
)


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------

def is_retryable_error(exc: Exception) -> bool:
    """Return True only if the error looks temporary and worth retrying."""
    # Never retry standard Python coding mistakes (bugs, not glitches)
    if isinstance(exc, (ValueError, TypeError, KeyError, AttributeError, SyntaxError)):
        return False

    # Built-in timeouts and connection drops are always safe to retry
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True

    # Check message text: permanent errors win over retryable ones
    msg = f"{type(exc).__name__}: {exc}".lower()
    if any(word in msg for word in NON_RETRYABLE_KEYWORDS):
        return False

    return any(word in msg for word in RETRYABLE_KEYWORDS)


def retry_call(
    fn: Callable[..., T],
    *args,
    retries: int = 2,
    base_delay: float = 1.2,
    max_delay: float = 8.0,
    label: str = "operation",
    **kwargs,
) -> T:
    """
    Run `fn(*args, **kwargs)` and automatically retry if a temporary error happens.
    - retries=2 means up to 3 total tries (1st try + 2 retries).
    - Wait time doubles each try (1.2s -> 2.4s -> ...) plus small random jitter
      so parallel agents don't hit the same API at the exact same millisecond.
    """
    max_retries = max(0, retries)
    last_exc: Exception | None = None

    # Attempt loop: try once, then retry only for retryable errors
    for attempt in range(max_retries + 1):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            last_exc = exc

            # Stop immediately on non-retryable errors or when out of retries
            if attempt >= max_retries or not is_retryable_error(exc):
                raise

            # Exponential backoff with small random jitter
            sleep_sec = min(max_delay, base_delay * (2 ** attempt)) + random.uniform(0.1, 0.5)
            print(
                f"[Retry] {label} failed (attempt {attempt + 1}/{max_retries + 1}): {exc}. "
                f"Retrying in {sleep_sec:.1f}s...",
                file=sys.stderr,
            )
            time.sleep(sleep_sec)

    # Safety net: should be unreachable, but keeps type checkers happy
    if last_exc is not None:
        raise last_exc
    raise RuntimeError(f"{label} failed without an exception.")