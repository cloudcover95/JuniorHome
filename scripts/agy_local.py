#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Standalone local Antigravity SDK CLI wrapper (`LocalOpenAIAgentConfig.lightweight()`).

Usage:
  python3 scripts/agy_local.py "Audit git status" --model qwen3.5:9b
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
        )
    )
    if res.get("ok") and "text" in res:
        sys.stdout.write(str(res["text"]) + "\n")
        return 0
    print(json.dumps(res, indent=2), file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
