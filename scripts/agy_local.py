#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Standalone local Antigravity SDK CLI wrapper (`LocalOpenAIAgentConfig.lightweight()`).

Usage:
  ~/.venvs/agy-local/bin/python scripts/agy_local.py "Audit git status" --model qwen3.5:9b
  ~/.venvs/agy-local/bin/python scripts/agy_local.py "Audit git status" --strict-llm
  python3 scripts/agy_local.py --status
  python3 scripts/agy_local.py --selftest
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ports.agent import agy_local  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="JuniorHome local Antigravity SDK CLI (127.0.0.1 only)")
    p.add_argument("prompt", nargs="?", default="", help="Prompt text")
    p.add_argument("--model", default=agy_local.DEFAULT_MODEL, help="Ollama/llama-server model tag (default qwen3.5:9b)")
    p.add_argument("--base-url", default=agy_local.DEFAULT_OLLAMA_BASE_URL, help="Loopback OpenAI-compatible base URL")
    p.add_argument("--no-trit-mcp", action="store_true", help="Do not attach juniorhome_trit_mcp stdio server")
    p.add_argument(
        "--no-autostart-ollama",
        action="store_true",
        help="Do not auto-start loopback `OLLAMA_HOST=127.0.0.1:11434 ollama serve` when port 11434 is down",
    )
    p.add_argument(
        "--strict-llm",
        action="store_true",
        help="Fail fast instead of falling back to C11/NEON junior_trit_mcpd when loopback LLM/weights are unavailable",
    )
    p.add_argument(
        "--strict-model",
        action="store_true",
        help="Require exact requested --model tag (do not substitute another installed 16 GB catalog model)",
    )
    p.add_argument("--timeout", type=float, default=90.0, help="Agent response timeout in seconds (default 90)")
    p.add_argument("--status", action="store_true", help="Show SDK, trit MCP, and 16 GB M4 model catalog status")
    p.add_argument("--selftest", action="store_true", help="Run offline selftest and emit receipt")
    args = p.parse_args(argv)

    if args.selftest:
        print(json.dumps(agy_local.selftest(), indent=2))
        return 0
    if args.status or not args.prompt:
        print(json.dumps(agy_local.sdk_status(base_url=args.base_url), indent=2))
        return 0

    res = asyncio.run(
        agy_local.run_agent(
            prompt=args.prompt,
            model=args.model,
            base_url=args.base_url,
            attach_trit_mcp=not args.no_trit_mcp,
            autostart_ollama=not args.no_autostart_ollama,
            trit_mcp_fallback=not args.strict_llm,
            strict_model=args.strict_model,
            timeout_s=args.timeout,
        )
    )
    if res.get("fallback_notice"):
        sys.stderr.write(str(res["fallback_notice"]) + "\n")
    if res.get("ok") and "text" in res:
        sys.stdout.write(str(res["text"]) + "\n")
        return 0
    print(json.dumps(res, indent=2), file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
