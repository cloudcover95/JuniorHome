#!/usr/bin/env python3
"""JuniorHome harness adapter for trit MCP kernel.
Protocol: goldend-osai-omega/1
Rate 0.05, mint=false, socket=false, model_pull=false, bind=127.0.0.1

Thin stdio bridge that existing Home harnesses can call instead of
older bitnetd / local MCP endpoints. Additive only.
"""
import json
import subprocess
import sys
from pathlib import Path

KERNEL_DIR = Path(__file__).resolve().parent
MCPD = KERNEL_DIR / "bin" / "junior_trit_mcpd"
PYTHON_BRIDGE = KERNEL_DIR / "trit_mcp_server.py"

def _rpc(method: str, params: dict | None = None) -> dict:
    """Send one JSON-RPC line to the MCP daemon (or Python fallback)."""
    req = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}}
    line = json.dumps(req) + "\n"
    # Prefer compiled daemon; fall back to Python T0/T1 bridge if present.
    if MCPD.exists():
        proc = subprocess.run(
            [str(MCPD)],
            input=line,
            text=True,
            capture_output=True,
            timeout=5,
        )
        out = proc.stdout.strip()
    elif PYTHON_BRIDGE.exists():
        proc = subprocess.run(
            [sys.executable, str(PYTHON_BRIDGE)],
            input=line,
            text=True,
            capture_output=True,
            timeout=5,
        )
        out = proc.stdout.strip()
    else:
        return {"error": "no_trit_mcp_binary_or_bridge"}
    try:
        return json.loads(out.splitlines()[-1]) if out else {"error": "empty_response"}
    except Exception as e:
        return {"error": str(e), "raw": out[:200]}

def ping() -> dict:
    return _rpc("ping")

def rank_context(query: str, repo: str | None = None, max_hits: int = 8) -> dict:
    return _rpc("rank_context", {"query": query, "repo": repo, "max_hits": max_hits})

def invoke_tool(name: str, args: dict) -> dict:
    return _rpc("tools/call", {"name": name, "arguments": args})

def home_runtime_tick(runtime: str) -> dict:
    """Thin adapter for the six JuniorHome runtimes."""
    mapping = {
        "vault": "juniorhome.runtime_tick",
        "media": "juniorhome.runtime_tick",
        "notes": "juniorhome.runtime_tick",
        "stock": "juniorhome.runtime_tick",
        "cad": "juniorhome.runtime_tick",
        "os": "juniorhome.runtime_tick",
    }
    tool = mapping.get(runtime, "juniorhome.runtime_tick")
    return invoke_tool(tool, {"runtime": runtime})

if __name__ == "__main__":
    print(json.dumps(ping(), indent=2))
