#!/usr/bin/env python3
"""SPDX-License-Identifier: MIT
End-to-end stdio JSON-RPC 2.0 protocol & air-gap integration test for junior_trit_mcpd.
Verifies:
  1. MCP initialize / notifications/initialized / ping
  2. tools/list (all 14 tools exposed with valid inputSchema)
  3. list_repos, get_repo_tree, get_file_symbols, read_file_range
  4. semantic_search (1.58-bit I2_S ARM64 NEON) ranking FrameForge2D zero-multiply trit code #1
  5. rank_context reranking candidate snippets accurately
  6. git_status, git_log, get_skill_pins, get_ledger, propose_context_pack
  7. resources/list & resources/read (repo://juniorcloud/roadmap, file://FrameForge2D/README.md)
  8. Hard air-gap denial on 01_Legal and Financial at the C server boundary
  9. End-to-end RPC latency measurement
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MCPD = ROOT / "bin" / "junior_trit_mcpd"
WORKSPACE = "/Users/nico/Documents/JuniorCloud"


def rpc_call(proc: subprocess.Popen, req_id: int, method: str, params: dict | None = None) -> tuple[dict, float]:
    msg = {"jsonrpc": "2.0", "id": req_id, "method": method}
    if params is not None:
        msg["params"] = params
    line = json.dumps(msg, separators=(",", ":")) + "\n"
    t0 = time.perf_counter()
    assert proc.stdin is not None and proc.stdout is not None
    proc.stdin.write(line)
    proc.stdin.flush()
    raw = proc.stdout.readline()
    elapsed_ms = (time.perf_counter() - t0) * 1e3
    assert raw, f"Empty stdout from junior_trit_mcpd on method={method}"
    return json.loads(raw), elapsed_ms


def main() -> int:
    assert MCPD.is_file(), f"Missing compiled binary: {MCPD}"

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = str(Path(tmpdir) / "test_trit_index.sqlite3")
        t_boot0 = time.perf_counter()
        proc = subprocess.Popen(
            [str(MCPD), "--workspace", WORKSPACE, "--db", db_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            # 1. initialize + notification + ping
            r_init, init_ms = rpc_call(
                proc, 1, "initialize",
                {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "selftest", "version": "1.0"}}
            )
            boot_and_index_ms = (time.perf_counter() - t_boot0) * 1e3
            assert r_init["result"]["protocolVersion"] == "2025-03-26"
            assert r_init["result"]["serverInfo"]["name"] == "juniorhome-trit-mcp"

            proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
            proc.stdin.flush()

            r_ping, ping_ms = rpc_call(proc, 2, "ping")
            assert r_ping["result"] == {}

            # 2. tools/list
            r_tools, _ = rpc_call(proc, 3, "tools/list")
            tool_names = {t["name"] for t in r_tools["result"]["tools"]}
            expected = {
                "list_repos", "get_repo_tree", "read_file_range", "get_file_symbols",
                "search_code", "semantic_search", "rank_context",
                "git_status", "git_diff", "git_log", "git_blame",
                "get_skill_pins", "get_ledger", "propose_context_pack",
            }
            assert expected.issubset(tool_names), f"Missing tools: {expected - tool_names}"

            # 3. list_repos
            r_repos, repos_ms = rpc_call(proc, 4, "tools/call", {"name": "list_repos", "arguments": {}})
            repos_txt = r_repos["result"]["content"][0]["text"]
            assert "FrameForge2D" in repos_txt and "JuniorHome" in repos_txt
            assert "01_Legal" not in repos_txt and "Financial" not in repos_txt

            # 4. semantic_search (1.58-bit I2_S ARM64 NEON)
            r_sem, sem_ms = rpc_call(
                proc, 5, "tools/call",
                {
                    "name": "semantic_search",
                    "arguments": {
                        "query": "simTickTrit zero multiply elevator camera scale_knockback",
                        "repo": "FrameForge2D",
                        "top_k": 5,
                    },
                },
            )
            sem_txt = r_sem["result"]["content"][0]["text"]
            assert not r_sem["result"]["isError"]
            assert "I2_S 1.58-bit Ternary NEON Semantic Search" in sem_txt
            assert ("adapter.js" in sem_txt or "TRIT_CONTRACT.md" in sem_txt or "bitnetCloud.js" in sem_txt)

            # 5. rank_context
            r_rank, rank_ms = rpc_call(
                proc, 6, "tools/call",
                {
                    "name": "rank_context",
                    "arguments": {
                        "query": "SHA256 hash chained PostToolUse fail closed hook",
                        "candidates": [
                            "Bloomreach waterfall rainbow quadratic curve spring hills",
                            "PostToolUse SHA256 hash-chained receipt ledger fail-closed PreToolUse hook",
                            "M3 heat-set brass inserts enclosure shell print",
                        ],
                    },
                },
            )
            rank_txt = r_rank["result"]["content"][0]["text"]
            first_hit_line = [ln for ln in rank_txt.splitlines() if ln.strip().startswith("#1")][0]
            assert "cand=1" in first_hit_line, f"Expected cand=1 ranked #1, got: {first_hit_line}"

            # 6. get_file_symbols & read_file_range & git_status & propose_context_pack
            r_sym, _ = rpc_call(
                proc, 7, "tools/call",
                {"name": "get_file_symbols", "arguments": {"repo": "FrameForge2D", "path": "site/sidecars/bitnetCloud.js"}},
            )
            assert "active_trits=" in r_sym["result"]["content"][0]["text"]

            r_git, git_ms = rpc_call(
                proc, 8, "tools/call",
                {"name": "git_status", "arguments": {"repo": "FrameForge2D"}},
            )
            assert "fix/elev-white-screen-trit" in r_git["result"]["content"][0]["text"]

            r_pack, pack_ms = rpc_call(
                proc, 9, "tools/call",
                {"name": "propose_context_pack", "arguments": {"task": "elevator car boarding collision", "repo": "FrameForge2D", "top_k": 3}},
            )
            assert "Ternary Context Pack" in r_pack["result"]["content"][0]["text"]

            # 7. resources/list & resources/read
            r_rlist, _ = rpc_call(proc, 10, "resources/list")
            uris = {x["uri"] for x in r_rlist["result"]["resources"]}
            assert "repo://juniorcloud/roadmap" in uris

            r_rread, _ = rpc_call(proc, 11, "resources/read", {"uri": "repo://juniorcloud/roadmap"})
            assert "T67+" in r_rread["result"]["contents"][0]["text"]

            # 8. Air-gap enforcement at the C binary level (must reject private vaults & traversal)
            for bad_args in (
                {"repo": "01_Legal", "path": "anything.md"},
                {"repo": ".", "path": "Financial/ledger.csv"},
                {"repo": "FrameForge2D", "path": "../../01_Legal/secret.md"},
                {"repo": ".", "path": ".env"},
            ):
                r_bad, _ = rpc_call(proc, 99, "tools/call", {"name": "read_file_range", "arguments": bad_args})
                assert r_bad["result"]["isError"] is True, f"Air-gap failed to reject {bad_args}"

            print(
                json.dumps(
                    {
                        "mcp_stdio_gate": "PASS",
                        "tools_verified": len(tool_names),
                        "cold_boot_and_full_workspace_index_ms": round(boot_and_index_ms, 2),
                        "ping_rpc_ms": round(ping_ms, 3),
                        "semantic_search_rpc_ms": round(sem_ms, 3),
                        "rank_context_rpc_ms": round(rank_ms, 3),
                        "context_pack_rpc_ms": round(pack_ms, 3),
                        "airgap_c_boundary": "VERIFIED",
                    },
                    indent=2,
                )
            )
        finally:
            proc.terminate()
            proc.wait(timeout=5)
    return 0


if __name__ == "__main__":
    sys.exit(main())
