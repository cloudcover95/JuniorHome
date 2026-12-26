#!/usr/bin/env python3
"""JuniorHome harness adapter for trit MCP kernel.
Protocol: goldend-osai-omega/1
Rate 0.05, mint=false, socket=false, model_pull=false, bind=127.0.0.1

Thin stdio bridge. After each runtime tick, emits a Gaia-mesh receipt.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

KERNEL_DIR = Path(__file__).resolve().parent
MCPD = KERNEL_DIR / "bin" / "junior_trit_mcpd"
PYTHON_BRIDGE = KERNEL_DIR / "trit_mcp_server.py"

try:
    from gaia_receipt_emitter import emit as emit_receipt
except ImportError:
    def emit_receipt(note: str, prev: str = "", pack: bytes = b"") -> str:
        return "no_emitter"

def _rpc(method: str, params: dict | None = None) -> dict:
    req = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}}
    line = json.dumps(req) + "\n"
    if MCPD.exists():
        proc = subprocess.run([str(MCPD)], input=line, text=True, capture_output=True, timeout=5)
        out = proc.stdout.strip()
    elif PYTHON_BRIDGE.exists():
        proc = subprocess.run([sys.executable, str(PYTHON_BRIDGE)], input=line, text=True, capture_output=True, timeout=5)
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
    """Tick one of the six runtimes and emit a Gaia receipt."""
    mapping = {
        "vault": "juniorhome.runtime_tick",
        "media": "juniorhome.runtime_tick",
        "notes": "juniorhome.runtime_tick",
        "stock": "juniorhome.runtime_tick",
        "cad": "juniorhome.runtime_tick",
        "os": "juniorhome.runtime_tick",
    }
    tool = mapping.get(runtime, "juniorhome.runtime_tick")
    result = invoke_tool(tool, {"runtime": runtime})
    close = emit_receipt(f"harness_tick runtime={runtime} ok={result.get('error') is None}")
    result["gaia_close"] = close
    return result

if __name__ == "__main__":
    print(json.dumps(home_runtime_tick("os"), indent=2))
