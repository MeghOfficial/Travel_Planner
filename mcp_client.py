import asyncio
import os
import shutil
import sys
import threading
from pathlib import Path
from typing import Any

import certifi
from dotenv import load_dotenv
from langchain_mcp_adapters.client import MultiServerMCPClient

ROOT_DIR = Path(__file__).resolve().parent
load_dotenv(ROOT_DIR / ".env")

os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

TAVILY_API_KEY = (os.getenv("TAVILY_API_KEY") or "").strip()
AVIATION_KEY = (
    os.getenv("AVIATION_STACK_API_KEY")
    or os.getenv("AVIATIONSTACK_API_KEY")
    or ""
).strip()

# Persistent background event loop so sync LangGraph nodes can invoke async MCP tools safely
_ASYNC_LOOP = asyncio.new_event_loop()
_ASYNC_THREAD = threading.Thread(target=_ASYNC_LOOP.run_forever, daemon=True)
_ASYNC_THREAD.start()


def run_async(coro: Any) -> Any:
    """Run a coroutine on the background event loop and wait for its result."""
    return asyncio.run_coroutine_threadsafe(coro, _ASYNC_LOOP).result()


def _resolve_aviationstack_cmd() -> tuple[str, list[str]] | None:
    """Find the installed aviationstack-mcp executable in the active venv or PATH."""
    exe_name = "aviationstack-mcp.exe" if os.name == "nt" else "aviationstack-mcp"
    venv_exe = Path(sys.executable).parent / exe_name
    if venv_exe.is_file():
        return str(venv_exe), []

    path_exe = shutil.which("aviationstack-mcp")
    if path_exe:
        return path_exe, []

    uvx_exe = shutil.which("uvx")
    if uvx_exe:
        return uvx_exe, ["aviationstack-mcp"]

    return None


def _build_server_connections() -> dict[str, dict[str, Any]]:
    connections: dict[str, dict[str, Any]] = {
        # 1. Custom Local MCP (Weather, Currency, Route Distance)
        "travel_utils": {
            "transport": "stdio",
            "command": sys.executable,
            "args": [str(ROOT_DIR / "mcp_servers" / "travel_utils_mcp.py")],
            "cwd": str(ROOT_DIR),
            "env": dict(os.environ),
        },
        # 3. Remote MCP #1: Kiwi.com live flight fares
        "kiwi": {
            "transport": "http",
            "url": "https://mcp.kiwi.com",
        },
        # 4. Remote MCP #2: trivago live hotel metasearch
        "trivago": {
            "transport": "http",
            "url": "https://mcp.trivago.com/mcp",
        },
    }

    # 2. Standard Local MCP: aviationstack-mcp
    aviation_cmd = _resolve_aviationstack_cmd()
    if aviation_cmd and AVIATION_KEY:
        cmd, args = aviation_cmd
        aviation_env = dict(os.environ)
        aviation_env["AVIATION_STACK_API_KEY"] = AVIATION_KEY
        connections["aviationstack"] = {
            "transport": "stdio",
            "command": cmd,
            "args": args,
            "env": aviation_env,
        }
    else:
        print(
            "[MCP] Warning: skipping 'aviationstack' (ensure aviationstack-mcp is installed and AVIATIONSTACK_API_KEY is set).",
            file=sys.stderr,
        )

    # 5. Remote MCP #3: Tavily web search
    if TAVILY_API_KEY:
        connections["tavily"] = {
            "transport": "http",
            "url": "https://mcp.tavily.com/mcp/",
            "headers": {"Authorization": f"Bearer {TAVILY_API_KEY}"},
        }
    else:
        print("[MCP] Warning: TAVILY_API_KEY missing; skipping remote Tavily MCP.", file=sys.stderr)

    return connections


mcp_client = MultiServerMCPClient(
    _build_server_connections(),
    tool_name_prefix=True,
    handle_tool_errors=True,
)

_TOOLS_BY_SERVER: dict[str, list] | None = None
_TOOLS_LOCK = threading.Lock()


async def _load_tools_by_server() -> dict[str, list]:
    loaded: dict[str, list] = {}
    for server_name in mcp_client.connections.keys():
        try:
            server_tools = await asyncio.wait_for(
                mcp_client.get_tools(server_name=server_name),
                timeout=30,
            )
            loaded[server_name] = list(server_tools)
            names = [t.name for t in server_tools]
            print(f"[MCP] Loaded {len(server_tools)} tools from '{server_name}': {names}")
        except BaseException as exc:
            loaded[server_name] = []
            print(f"[MCP] Skipped '{server_name}' ({type(exc).__name__}: {exc})", file=sys.stderr)
    return loaded


def get_mcp_tools_by_server(force_reload: bool = False) -> dict[str, list]:
    """Return cached LangChain tools grouped by MCP server name."""
    global _TOOLS_BY_SERVER
    with _TOOLS_LOCK:
        if _TOOLS_BY_SERVER is None or force_reload:
            _TOOLS_BY_SERVER = run_async(_load_tools_by_server())
        return _TOOLS_BY_SERVER


def get_server_tools(*server_names: str, allow_names: set[str] | None = None) -> list:
    """Return a flat list of LangChain tools for the specified MCP servers (optionally filtered by name)."""
    by_server = get_mcp_tools_by_server()
    selected: list = []
    for name in server_names:
        for tool_obj in by_server.get(name, []):
            if allow_names is None or tool_obj.name in allow_names:
                selected.append(tool_obj)
    return selected


def call_mcp_tool(tool_obj: Any, args: dict[str, Any]) -> str:
    """Invoke an async MCP LangChain tool safely from sync code and normalize text output."""
    result = run_async(tool_obj.ainvoke(args))
    if isinstance(result, str):
        return result
    if isinstance(result, list):
        parts = []
        for item in result:
            if isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    return str(result)


if __name__ == "__main__":
    grouped = get_mcp_tools_by_server(force_reload=True)
    print("\n=== 5-Server MCP Summary ===")
    for srv, srv_tools in grouped.items():
        print(f"- {srv}: {len(srv_tools)} tools")

    utils = {t.name: t for t in grouped.get("travel_utils", [])}
    if "travel_utils_get_weather_forecast" in utils:
        print("\n=== Weather Smoke Test ===")
        print(call_mcp_tool(utils["travel_utils_get_weather_forecast"], {"city": "Dubai", "days": 3}))
    if "travel_utils_convert_currency" in utils:
        print("\n=== Currency Smoke Test ===")
        print(call_mcp_tool(utils["travel_utils_convert_currency"], {"amount": 100, "from_currency": "USD", "to_currency": "INR"}))