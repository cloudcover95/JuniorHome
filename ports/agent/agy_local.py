#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Local Antigravity Python SDK wrapper (LocalOpenAIAgentConfig.lightweight() + trit MCP).

Important operator corrections encoded as hard checks:
  1. There is NO official `qwen:12b` Ollama checkpoint. Use `qwen3.5:9b` (clean <10 GB),
     `gemma4:12b` (actual 12B slot), `bonsai-2:27b` (ternary Qwen 3.8 27B, tight),
     `qwen3:14b` (tight), or `junior-bitnet-4b-tq2` (llama-server :8080).
  2. Commercial Antigravity Desktop / `agy` CLI cannot point at Ollama directly;
     loopback OpenAI-compatible endpoints work strictly via `google-antigravity` Python SDK
     `LocalOpenAIAgentConfig(model=..., base_url=...).lightweight()`.
  3. Zero auto-pulls (`model_pull=False`). Loopback-only (`127.0.0.1` / `localhost` / `::1`).
"""
from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import json
import sys
import urllib.request
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional
from urllib.parse import urlparse

PROTOCOL = "goldend-osai-omega/1"
RATE = 0.05
DEFAULT_MODEL = "qwen3.5:9b"
DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434/v1"
DEFAULT_LLAMA_SERVER_URL = "http://127.0.0.1:8080/v1"
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
MODEL_PULL = False

MODEL_CATALOG: Dict[str, Dict[str, Any]] = {
    "qwen3.5:9b": {
        "size_gb": 6.55,
        "fit_16gb": "clean",
        "kv_cache": "q8_0",
        "context_length": 32768,
        "backend": "ollama",
        "role": "Strongest native Qwen under 10 GB; tool calling + thinking mode",
    },
    "gemma4:12b": {
        "size_gb": 8.02,
        "qat_size_gb": 7.15,
        "fit_16gb": "clean",
        "kv_cache": "q8_0",
        "context_length": 32768,
        "backend": "ollama",
        "role": "Official 12B slot with native function calling",
    },
    "bonsai-2:27b": {
        "size_gb": 8.26,
        "fit_16gb": "tight",
        "kv_cache": "q8_0",
        "context_length": 32768,
        "backend": "ollama",
        "role": "Ternary Qwen 3.8 27B; coding/tool-use, keep ctx 32K-64K",
    },
    "qwen3:14b": {
        "size_gb": 9.0,
        "fit_16gb": "tight",
        "kv_cache": "q8_0",
        "context_length": 16384,
        "backend": "ollama",
        "role": "14B dense fallback; limited KV headroom on 16 GB M4",
    },
    "junior-bitnet-4b-tq2": {
        "size_gb": 1.08,
        "fit_16gb": "ultra_lean",
        "kv_cache": "q8_0",
        "context_length": 32768,
        "backend": "llama-server",
        "role": "In-house TQ2_0 GGUF slot via 127.0.0.1:8080/v1 (zero cloud)",
    },
}

DISALLOWED_MODEL_TAGS = {
    "qwen:12b": "No official qwen:12b checkpoint in Ollama. Use gemma4:12b (12B slot) or qwen3.5:9b (<10 GB).",
}


def validate_model_and_url(model: str, base_url: str) -> Dict[str, Any]:
    """Validate model tag corrections and enforce loopback-only OpenAI base URL."""
    m = (model or "").strip()
    url = (base_url or "").strip().rstrip("/")
    errors: List[str] = []
    if m.lower() in DISALLOWED_MODEL_TAGS:
        errors.append(DISALLOWED_MODEL_TAGS[m.lower()])
    try:
        parsed = urlparse(url)
        is_loop = parsed.scheme in ("http", "https") and (parsed.hostname or "") in LOOPBACK_HOSTS
    except Exception:
        is_loop = False
    if not is_loop:
        errors.append(f"Non-loopback base_url rejected: {url} (only 127.0.0.1 / localhost / ::1 allowed)")
    return {
        "ok": len(errors) == 0,
        "model": m,
        "base_url": url,
        "known_in_16gb_catalog": m in MODEL_CATALOG,
        "catalog_entry": MODEL_CATALOG.get(m),
        "errors": errors,
        "model_pull": MODEL_PULL,
    }


def _find_trit_mcp_command() -> Optional[Dict[str, Any]]:
    repo_root = Path(__file__).resolve().parents[2]
    mcp_bin = repo_root / "kernel" / "trit_mcp" / "bin" / "junior_trit_mcpd"
    if mcp_bin.is_file():
        return {"name": "juniorhome_trit_mcp", "command": str(mcp_bin), "args": [], "kind": "c11_neon_stdio"}
    mcp_py = repo_root / "kernel" / "trit_mcp" / "trit_mcp_server.py"
    if mcp_py.is_file():
        return {"name": "juniorhome_trit_mcp", "command": sys.executable, "args": [str(mcp_py)], "kind": "python_stdio"}
    return None


def _is_sdk_installed() -> bool:
    try:
        return importlib.util.find_spec("google") is not None and importlib.util.find_spec("google.antigravity") is not None
    except ModuleNotFoundError:
        return False


def sdk_status(base_url: str = DEFAULT_OLLAMA_BASE_URL) -> Dict[str, Any]:
    """Probe google-antigravity SDK, local trit_mcp server, and loopback /v1/models."""
    sdk_installed = _is_sdk_installed()
    mcp = _find_trit_mcp_command()
    url = base_url.rstrip("/")
    val = validate_model_and_url(DEFAULT_MODEL, url)
    reachable = False
    models: List[str] = []
    probe_note = "not_loopback"
    if val["ok"]:
        try:
            with urllib.request.urlopen(url + "/models", timeout=1.0) as resp:
                if resp.status == 200:
                    reachable = True
                    payload = json.loads(resp.read().decode("utf-8"))
                    models = [str(item.get("id", "")) for item in payload.get("data", []) if item.get("id")]
                    probe_note = "ok"
        except Exception as exc:
            probe_note = f"unreachable:{type(exc).__name__}"
    return {
        "protocol": PROTOCOL,
        "python_version": sys.version.split()[0],
        "sdk_package": "google-antigravity",
        "sdk_installed": sdk_installed,
        "sdk_install_hint": "python3.11 -m venv ~/.venvs/agy-local && ~/.venvs/agy-local/bin/pip install google-antigravity",
        "local_openai_config": "LocalOpenAIAgentConfig(model=..., base_url=..., mcp_servers=[...]).lightweight()",
        "trit_mcp_stdio": mcp,
        "endpoint": {"base_url": url, "reachable": reachable, "models": models, "note": probe_note},
        "model_catalog": MODEL_CATALOG,
        "model_pull": MODEL_PULL,
    }


def _direct_loopback_chat(base_url: str, model: str, prompt: str, timeout: float = 60.0) -> Dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    body = json.dumps(
        {"model": model, "messages": [{"role": "user", "content": prompt}], "stream": False}
    ).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return {"ok": True, "text": data["choices"][0]["message"]["content"], "backend": f"direct_v1:{model}"}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


async def run_agent(
    prompt: str,
    model: str = DEFAULT_MODEL,
    base_url: str = DEFAULT_OLLAMA_BASE_URL,
    attach_trit_mcp: bool = True,
    direct_v1_fallback: bool = True,
) -> Dict[str, Any]:
    """Run prompt through OSai guardrails -> LocalOpenAIAgentConfig.lightweight() -> loopback."""
    check = validate_model_and_url(model, base_url)
    if not check["ok"]:
        return {"protocol": PROTOCOL, "ok": False, "errors": check["errors"]}

    try:
        from ports.osai import guardrails
        g = guardrails.check_request(prompt, task="agent")
        if isinstance(g, dict) and g.get("action") == "block":
            return {"protocol": PROTOCOL, "ok": False, "errors": ["blocked_by_osai_guardrails"], "guard": g}
    except Exception:
        pass

    if _is_sdk_installed():
        from google.antigravity import Agent, LocalOpenAIAgentConfig, types  # type: ignore

        mcp_servers: List[Any] = []
        mcp_spec = _find_trit_mcp_command() if attach_trit_mcp else None
        if mcp_spec:
            mcp_servers.append(
                types.McpStdioServer(
                    name=mcp_spec["name"],
                    command=mcp_spec["command"],
                    args=mcp_spec["args"],
                )
            )
        config = LocalOpenAIAgentConfig(
            model=model,
            base_url=base_url,
            mcp_servers=mcp_servers,
        ).lightweight()
        chunks: List[str] = []
        async with Agent(config) as agent:
            response = await agent.chat(prompt)
            async for token in response:
                chunks.append(str(token))
        return {
            "protocol": PROTOCOL,
            "ok": True,
            "backend": "google_antigravity_sdk_lightweight",
            "model": model,
            "base_url": base_url,
            "trit_mcp_attached": bool(mcp_spec),
            "text": "".join(chunks),
        }

    if direct_v1_fallback:
        res = _direct_loopback_chat(base_url, model, prompt)
        res["protocol"] = PROTOCOL
        res["sdk_note"] = "google-antigravity not installed in this Python; used stdlib loopback /v1/chat/completions"
        return res

    return {
        "protocol": PROTOCOL,
        "ok": False,
        "error": "google-antigravity SDK not installed in active interpreter",
        "install_hint": sdk_status(base_url)["sdk_install_hint"],
    }


def selftest(prev_tip: str = "9d43d1f") -> Dict[str, Any]:
    bad_qwen = validate_model_and_url("qwen:12b", DEFAULT_OLLAMA_BASE_URL)
    assert bad_qwen["ok"] is False and "gemma4:12b" in bad_qwen["errors"][0]

    bad_url = validate_model_and_url("qwen3.5:9b", "https://api.example.com/v1")
    assert bad_url["ok"] is False

    for good in ("qwen3.5:9b", "gemma4:12b", "bonsai-2:27b", "qwen3:14b", "junior-bitnet-4b-tq2"):
        r = validate_model_and_url(good, DEFAULT_OLLAMA_BASE_URL)
        assert r["ok"] is True and r["known_in_16gb_catalog"] is True

    llama_ok = validate_model_and_url("junior-bitnet-4b-tq2", DEFAULT_LLAMA_SERVER_URL)
    assert llama_ok["ok"] is True

    st = sdk_status(DEFAULT_OLLAMA_BASE_URL)
    assert st["model_pull"] is False
    note = (
        f"receipt: ports/agent/agy_local selftest | catalog={len(MODEL_CATALOG)} "
        f"| qwen12b_rejected=true | sdk_installed={st['sdk_installed']} | rate={RATE}"
    )
    h = hashlib.sha256()
    h.update(prev_tip.encode("utf-8"))
    h.update(json.dumps(sorted(MODEL_CATALOG.keys())).encode("utf-8"))
    h.update(note.encode("utf-8"))
    return {
        "protocol": PROTOCOL,
        "selftest": "PASS",
        "qwen_12b_rejected": True,
        "non_loopback_rejected": True,
        "models_16gb": sorted(MODEL_CATALOG.keys()),
        "sdk_installed": st["sdk_installed"],
        "trit_mcp_ready": st["trit_mcp_stdio"] is not None,
        "model_pull": MODEL_PULL,
        "note": note,
        "close": h.hexdigest()[:16],
    }


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        print(json.dumps(selftest(), indent=2))
    else:
        print(json.dumps(sdk_status(), indent=2))
