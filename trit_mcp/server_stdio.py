#!/usr/bin/env python3
"""Minimal stdio MCP server skeleton for Trit MCP Kernel (Phase 0).
Speaks goldend-osai-omega/1. Loopback only. No sockets opened.
Tools: ping, rank_context (stub), invoke_harness (stub).
"""
from __future__ import annotations

import json
import sys
import time
from typing import Any, Dict

from trit_mcp.kernel_core import PROTOCOL_ID, winsor_p95_i2s

def handle_request(req: Dict[str, Any]) -> Dict[str, Any]:
    method = req.get("method", "")
    req_id = req.get("id")
    params = req.get("params", {})

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2025-06-18",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "trit-mcp-kernel", "version": "0.1.0-phase0"},
                "protocol": PROTOCOL_ID,
            },
        }

    if method == "tools/call":
        name = params.get("name", "")
        args = params.get("arguments", {})
        t0 = time.perf_counter()
        if name == "ping":
            result = {"ok": True, "protocol": PROTOCOL_ID, "ts": time.time()}
        elif name == "rank_context":
            query = args.get("query", "")
            # stub: return empty ranked list
            result = {"ok": True, "query": query, "top_k": [], "ms": 0.0}
        elif name == "invoke_harness":
            harness = args.get("harness", "")
            op = args.get("op", "")
            result = {"ok": True, "harness": harness, "op": op, "note": "phase0 stub"}
        else:
            result = {"ok": False, "error": f"unknown tool {name}"}
        ms = (time.perf_counter() - t0) * 1000.0
        result["ms"] = round(ms, 4)
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "content": [{"type": "text", "text": json.dumps(result)}],
                "isError": not result.get("ok", False),
            },
        }

    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": "method not found"}}

def main() -> int:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            resp = handle_request(req)
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
        except Exception as e:
            err = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(e)}}
            sys.stdout.write(json.dumps(err) + "\n")
            sys.stdout.flush()
    return 0

if __name__ == "__main__":
    sys.exit(main())
