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
  4. Preflight-gated before entering `Agent(config)` so an unstarted `127.0.0.1:11434`
     daemon or unpulled model tag never triggers infinite SDK HTTP connection-refused
     retry storms: auto-starts loopback-only `ollama serve` (`OLLAMA_HOST=127.0.0.1:11434`,
     `q8_0` KV cache) when installed, checks `/v1/models` + `/api/tags`, and falls back
     cleanly to the native C11+NEON `junior_trit_mcpd` stdio kernel when weights are absent.
"""
from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

PROTOCOL = "goldend-osai-omega/1"
RATE = 0.05
DEFAULT_MODEL = "qwen3.5:9b"
DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434/v1"
DEFAULT_LLAMA_SERVER_URL = "http://127.0.0.1:8080/v1"
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
MODEL_PULL = False
_LOOPBACK_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

OLLAMA_16GB_LOOPBACK_ENV: Dict[str, str] = {
    "OLLAMA_HOST": "127.0.0.1:11434",
    "OLLAMA_FLASH_ATTENTION": "1",
    "OLLAMA_KV_CACHE_TYPE": "q8_0",
    "OLLAMA_CONTEXT_LENGTH": "32768",
}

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

CATALOG_PRIORITY: Tuple[str, ...] = (
    "qwen3.5:9b",
    "gemma4:12b",
    "bonsai-2:27b",
    "qwen3:14b",
    "junior-bitnet-4b-tq2",
)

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


def _resolve_workspace_root() -> Path:
    for env_key in ("JUNIORCLOUD_WORKSPACE", "JUNIORCLOUD"):
        env_val = os.environ.get(env_key, "").strip()
        if env_val and Path(env_val).is_dir():
            return Path(env_val).resolve()
    repo_root = Path(__file__).resolve().parents[2]
    for anc in repo_root.parents:
        if (anc / "docs" / "ECOSYSTEM_MAP.md").is_file():
            return anc
    return repo_root


def _find_trit_mcp_command() -> Optional[Dict[str, Any]]:
    repo_root = Path(__file__).resolve().parents[2]
    ws_root = _resolve_workspace_root()
    receipts_dir = ws_root / ".agents" / "receipts"
    if receipts_dir.is_dir():
        db_path = receipts_dir / "trit_mcp_index.sqlite3"
    else:
        db_path = Path(tempfile.gettempdir()) / "juniorhome_trit_mcp_index.sqlite3"

    mcp_bin = repo_root / "kernel" / "trit_mcp" / "bin" / "junior_trit_mcpd"
    if mcp_bin.is_file():
        return {
            "name": "juniorhome_trit_mcp",
            "command": str(mcp_bin),
            "args": ["--workspace", str(ws_root), "--db", str(db_path)],
            "workspace": str(ws_root),
            "kind": "c11_neon_stdio",
        }
    mcp_py = repo_root / "kernel" / "trit_mcp" / "trit_mcp_server.py"
    if mcp_py.is_file():
        return {
            "name": "juniorhome_trit_mcp",
            "command": sys.executable,
            "args": [str(mcp_py)],
            "workspace": str(ws_root),
            "kind": "python_stdio",
        }
    return None


def _find_ollama_binary() -> Optional[str]:
    found = shutil.which("ollama")
    if found:
        return found
    for cand in ("/usr/local/bin/ollama", "/opt/homebrew/bin/ollama"):
        if Path(cand).is_file() and os.access(cand, os.X_OK):
            return cand
    return None


def _is_sdk_installed() -> bool:
    try:
        return importlib.util.find_spec("google") is not None and importlib.util.find_spec("google.antigravity") is not None
    except ModuleNotFoundError:
        return False


def probe_loopback_endpoint(base_url: str, timeout: float = 0.8) -> Dict[str, Any]:
    """Probe loopback OpenAI `/v1/models` (plus Ollama `/api/tags` when on :11434)."""
    url = (base_url or "").strip().rstrip("/")
    val = validate_model_and_url(DEFAULT_MODEL, url)
    if not val["ok"]:
        return {"base_url": url, "reachable": False, "models": [], "note": "not_loopback"}

    reachable = False
    models: List[str] = []
    probe_note = "unreachable"
    try:
        with _LOOPBACK_OPENER.open(url + "/models", timeout=timeout) as resp:
            if resp.status == 200:
                reachable = True
                payload = json.loads(resp.read().decode("utf-8"))
                models = [str(item.get("id", "")) for item in payload.get("data", []) if item.get("id")]
                probe_note = "ok"
    except Exception as exc:
        probe_note = f"unreachable:{type(exc).__name__}"

    parsed = urlparse(url)
    if (parsed.port == 11434 or url.endswith(":11434/v1")) and (not reachable or not models):
        root_http = f"{parsed.scheme}://{parsed.hostname}:{parsed.port or 11434}"
        try:
            with _LOOPBACK_OPENER.open(root_http + "/api/tags", timeout=timeout) as resp:
                if resp.status == 200:
                    reachable = True
                    payload = json.loads(resp.read().decode("utf-8"))
                    tags = [str(m.get("name", "")) for m in payload.get("models", []) if m.get("name")]
                    for t in tags:
                        if t not in models:
                            models.append(t)
                    probe_note = "ok"
        except Exception as exc:
            if not reachable:
                probe_note = f"unreachable:{type(exc).__name__}"

    return {"base_url": url, "reachable": reachable, "models": models, "note": probe_note}


def ensure_loopback_ollama(
    base_url: str = DEFAULT_OLLAMA_BASE_URL,
    autostart: bool = True,
    wait_s: float = 3.5,
) -> Dict[str, Any]:
    """Probe loopback endpoint; if :11434 is down and ollama is installed, spawn loopback `ollama serve`."""
    initial = probe_loopback_endpoint(base_url, timeout=0.6)
    initial["autostarted"] = False
    initial["ollama_binary"] = _find_ollama_binary()
    if initial["reachable"] or not autostart:
        return initial

    parsed = urlparse(base_url.rstrip("/"))
    if (parsed.hostname or "") not in LOOPBACK_HOSTS or (parsed.port or 11434) != 11434:
        return initial

    ollama_bin = initial["ollama_binary"]
    if not ollama_bin:
        initial["note"] = f"{initial['note']};ollama_binary_not_found"
        return initial

    env = dict(os.environ)
    for k, v in OLLAMA_16GB_LOOPBACK_ENV.items():
        env[k] = v
    # Enforce loopback host strictly even if caller had a wildcard host in shell env
    env["OLLAMA_HOST"] = f"127.0.0.1:{parsed.port or 11434}"

    log_path = Path(tempfile.gettempdir()) / "juniorhome_ollama_loopback.log"
    try:
        log_fh = log_path.open("ab")
        subprocess.Popen(
            [ollama_bin, "serve"],
            stdin=subprocess.DEVNULL,
            stdout=log_fh,
            stderr=log_fh,
            env=env,
            start_new_session=True,
            close_fds=True,
        )
        log_fh.close()
    except OSError as exc:
        initial["note"] = f"{initial['note']};autostart_failed:{type(exc).__name__}"
        return initial

    deadline = time.monotonic() + max(0.5, wait_s)
    while time.monotonic() < deadline:
        time.sleep(0.25)
        cur = probe_loopback_endpoint(base_url, timeout=0.5)
        if cur["reachable"]:
            cur["autostarted"] = True
            cur["ollama_binary"] = ollama_bin
            cur["log_path"] = str(log_path)
            return cur

    initial["note"] = f"{initial['note']};autostart_timeout"
    return initial


def resolve_installed_model(
    requested: str,
    installed_models: Sequence[str],
    strict_model: bool = False,
) -> Tuple[Optional[str], str]:
    """Match requested tag against locally present models (`model_pull=False` — never pulls)."""
    if not installed_models:
        return None, "no_local_models_loaded"

    req = requested.strip()
    req_low = req.lower()
    for m in installed_models:
        if m.lower() == req_low:
            return m, "exact"

    req_base = req_low.split(":", 1)[0]
    for m in installed_models:
        ml = m.lower()
        if ml.startswith(req_low) or (":" not in req and ml.split(":", 1)[0] == req_base):
            return m, "variant_match"

    if strict_model:
        return None, "requested_model_not_installed"

    for pref in CATALOG_PRIORITY:
        pl = pref.lower()
        for m in installed_models:
            if m.lower() == pl or m.lower().startswith(pl):
                return m, f"substituted_catalog:{m}"

    return installed_models[0], f"substituted_installed:{installed_models[0]}"


def sdk_status(base_url: str = DEFAULT_OLLAMA_BASE_URL) -> Dict[str, Any]:
    """Probe google-antigravity SDK, local trit_mcp server, and loopback /v1/models."""
    sdk_installed = _is_sdk_installed()
    mcp = _find_trit_mcp_command()
    ep = probe_loopback_endpoint(base_url, timeout=0.8)
    ep["ollama_binary"] = _find_ollama_binary()
    llama_ep = probe_loopback_endpoint(DEFAULT_LLAMA_SERVER_URL, timeout=0.4)
    return {
        "protocol": PROTOCOL,
        "python_version": sys.version.split()[0],
        "sdk_package": "google-antigravity",
        "sdk_installed": sdk_installed,
        "sdk_install_hint": "python3 -m venv ~/.venvs/agy-local && ~/.venvs/agy-local/bin/pip install google-antigravity",
        "local_openai_config": "LocalOpenAIAgentConfig(model=..., base_url=..., mcp_servers=[...]).lightweight()",
        "trit_mcp_stdio": mcp,
        "endpoint": ep,
        "llama_server_endpoint": llama_ep,
        "ollama_loopback_env": OLLAMA_16GB_LOOPBACK_ENV,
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
        with _LOOPBACK_OPENER.open(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return {"ok": True, "text": data["choices"][0]["message"]["content"], "backend": f"direct_v1:{model}"}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def _extract_repo_hint(prompt: str, ws_root: Path) -> Optional[str]:
    low = prompt.lower()
    try:
        entries = sorted(p.name for p in ws_root.iterdir() if (p / ".git").exists())
    except OSError:
        entries = []
    for name in sorted(entries, key=len, reverse=True):
        if name.lower() in low:
            return name
    return None


def _run_trit_mcp_direct(prompt: str, mcp_spec: Dict[str, Any], fallback_reason: str) -> Dict[str, Any]:
    """Execute workspace/Git/semantic query deterministically via C11+NEON junior_trit_mcpd over stdio."""
    ws_root = Path(mcp_spec.get("workspace") or _resolve_workspace_root())
    repo_hint = _extract_repo_hint(prompt, ws_root)
    low = prompt.lower()

    calls: List[Tuple[str, Dict[str, Any]]] = []
    if mcp_spec.get("kind") == "c11_neon_stdio":
        if any(k in low for k in ("git status", "audit git", "status", "repos", "branches", "dirty")):
            calls.append(("list_repos", {}))
            targets = [repo_hint] if repo_hint else ["JuniorHome-live", "FrameForge2D", "JuniorLLM", "BitNet-mlx", "JuniorClimbs"]
            for r in targets:
                if r and (ws_root / r / ".git").exists():
                    calls.append(("git_status", {"repo": r}))
        elif "diff" in low:
            calls.append(("git_diff", {"repo": repo_hint or "JuniorHome-live"}))
        elif any(k in low for k in ("git log", "recent commit", "commits", "history")):
            calls.append(("git_log", {"repo": repo_hint or "JuniorHome-live", "limit": 8}))
        elif any(k in low for k in ("skill pin", "skill-pin", "roadmap", "invariant", "gate")):
            calls.append(("get_skill_pins", {}))
        elif any(k in low for k in ("ledger", "receipt", "sha256")):
            calls.append(("get_ledger", {"tail": 10}))
        elif any(k in low for k in ("tree", "list files", "directory")):
            calls.append(("get_repo_tree", {"repo": repo_hint or ".", "max_depth": 2}))
        else:
            args_pack: Dict[str, Any] = {"task": prompt, "top_k": 6}
            if repo_hint:
                args_pack["repo"] = repo_hint
            calls.append(("propose_context_pack", args_pack))
    else:
        calls.append(
            (
                "trit_semantic_search",
                {"query": prompt, "target_dir": str(ws_root / repo_hint) if repo_hint else str(ws_root), "top_k": 6},
            )
        )

    rpc_lines = [
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "agy_local_fallback", "version": "0.2.0"},
                },
            }
        ),
        json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
    ]
    for idx, (tool_name, tool_args) in enumerate(calls, start=2):
        rpc_lines.append(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": idx,
                    "method": "tools/call",
                    "params": {"name": tool_name, "arguments": tool_args},
                }
            )
        )

    cmd = [mcp_spec["command"]] + list(mcp_spec.get("args", []))
    try:
        proc = subprocess.run(
            cmd,
            input="\n".join(rpc_lines) + "\n",
            text=True,
            capture_output=True,
            timeout=15.0,
        )
    except Exception as exc:
        return {"protocol": PROTOCOL, "ok": False, "error": f"trit_mcp_exec_failed:{type(exc).__name__}:{exc}"}

    sections: List[str] = []
    for raw_line in proc.stdout.splitlines():
        s = raw_line.strip()
        if not s.startswith("{"):
            continue
        try:
            msg = json.loads(s)
        except json.JSONDecodeError:
            continue
        req_id = msg.get("id")
        if isinstance(req_id, int) and req_id >= 2:
            tool_label = calls[req_id - 2][0]
            tool_args = calls[req_id - 2][1]
            hdr = f"### [{tool_label}]" + (f" ({tool_args['repo']})" if "repo" in tool_args else "")
            content = msg.get("result", {}).get("content", [])
            body = "\n".join(str(c.get("text", "")) for c in content if isinstance(c, dict)).strip()
            if body:
                sections.append(f"{hdr}\n{body}")

    if not sections:
        return {
            "protocol": PROTOCOL,
            "ok": False,
            "error": "trit_mcp_empty_output",
            "stderr": proc.stderr.strip()[:300],
        }

    return {
        "protocol": PROTOCOL,
        "ok": True,
        "backend": "trit_mcp_c11_neon_fallback",
        "fallback_reason": fallback_reason,
        "fallback_notice": (
            f"[agy_local] {fallback_reason} (model_pull=False preserved); "
            f"executed deterministically via C11/NEON junior_trit_mcpd."
        ),
        "text": "\n\n".join(sections),
    }


async def run_agent(
    prompt: str,
    model: str = DEFAULT_MODEL,
    base_url: str = DEFAULT_OLLAMA_BASE_URL,
    attach_trit_mcp: bool = True,
    direct_v1_fallback: bool = True,
    autostart_ollama: bool = True,
    trit_mcp_fallback: bool = True,
    strict_model: bool = False,
    timeout_s: float = 90.0,
) -> Dict[str, Any]:
    """Run prompt through OSai guardrails -> preflighted LocalOpenAIAgentConfig.lightweight() -> Trit-MCP fallback."""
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

    mcp_spec = _find_trit_mcp_command() if (attach_trit_mcp or trit_mcp_fallback) else None

    # 1. Preflight loopback OpenAI endpoint (and auto-start loopback `ollama serve` if installed & down)
    ep = ensure_loopback_ollama(base_url=base_url, autostart=autostart_ollama)
    active_url = ep["base_url"]
    resolved_model: Optional[str] = None
    resolution_note = ep["note"]

    if ep["reachable"]:
        resolved_model, resolution_note = resolve_installed_model(model, ep["models"], strict_model=strict_model)

    # Secondary loopback check: if :11434 had no models / wasn't reachable, check llama-server :8080
    if resolved_model is None and active_url != DEFAULT_LLAMA_SERVER_URL and not strict_model:
        llama_ep = probe_loopback_endpoint(DEFAULT_LLAMA_SERVER_URL, timeout=0.5)
        if llama_ep["reachable"] and llama_ep["models"]:
            cand_m, cand_note = resolve_installed_model(model, llama_ep["models"], strict_model=False)
            if cand_m is not None:
                ep = llama_ep
                active_url = DEFAULT_LLAMA_SERVER_URL
                resolved_model = cand_m
                resolution_note = f"llama_server_8080:{cand_note}"

    # 2. If endpoint is down or no local model weights exist yet, NEVER enter the SDK retry storm
    if not ep["reachable"] or resolved_model is None:
        if not ep["reachable"]:
            reason = (
                f"Loopback endpoint {active_url} unreachable ({ep['note']}). "
                f"Start with: ./scripts/ollama_loopback_env.sh serve"
            )
        else:
            reason = (
                f"Loopback {active_url} is online (installed={ep['models']}), "
                f"but '{model}' is not pulled locally (operator command: ollama pull {model})"
            )

        if trit_mcp_fallback and mcp_spec is not None:
            return _run_trit_mcp_direct(prompt=prompt, mcp_spec=mcp_spec, fallback_reason=reason)

        return {
            "protocol": PROTOCOL,
            "ok": False,
            "error": "loopback_llm_unavailable",
            "reason": reason,
            "endpoint": ep,
            "requested_model": model,
            "model_pull": MODEL_PULL,
            "operator_hints": [
                "/Users/nico/Documents/JuniorCloud/JuniorHome-live/scripts/ollama_loopback_env.sh serve",
                f"ollama pull {model}   # manual operator action only; model_pull=False",
            ],
        }

    # 3. Endpoint reachable AND model verified present locally -> run Antigravity SDK or direct /v1
    if _is_sdk_installed():
        os.environ.setdefault("OPENAI_API_KEY", "loopback-local")
        os.environ["NO_PROXY"] = "127.0.0.1,localhost,::1"
        os.environ["no_proxy"] = "127.0.0.1,localhost,::1"
        from google.antigravity import Agent, LocalOpenAIAgentConfig, types  # type: ignore

        mcp_servers: List[Any] = []
        if attach_trit_mcp and mcp_spec is not None:
            mcp_servers.append(
                types.McpStdioServer(
                    name=mcp_spec["name"],
                    command=mcp_spec["command"],
                    args=mcp_spec["args"],
                )
            )
        config = LocalOpenAIAgentConfig(
            model=resolved_model,
            base_url=active_url,
            mcp_servers=mcp_servers,
        ).lightweight()
        chunks: List[str] = []
        try:
            async def _stream_chat() -> None:
                async with Agent(config) as agent:
                    response = await agent.chat(prompt)
                    async for token in response:
                        chunks.append(str(token))

            await asyncio.wait_for(_stream_chat(), timeout=timeout_s)
            out: Dict[str, Any] = {
                "protocol": PROTOCOL,
                "ok": True,
                "backend": "google_antigravity_sdk_lightweight",
                "model": resolved_model,
                "requested_model": model,
                "model_resolution": resolution_note,
                "base_url": active_url,
                "autostarted_ollama": bool(ep.get("autostarted")),
                "trit_mcp_attached": bool(attach_trit_mcp and mcp_spec),
                "text": "".join(chunks),
            }
            if resolved_model != model:
                out["fallback_notice"] = (
                    f"[agy_local] Requested '{model}' not in local store (model_pull=False); "
                    f"used installed local model '{resolved_model}'."
                )
            return out
        except Exception as exc:
            if trit_mcp_fallback and mcp_spec is not None:
                return _run_trit_mcp_direct(
                    prompt=prompt,
                    mcp_spec=mcp_spec,
                    fallback_reason=f"SDK stream error ({type(exc).__name__}: {exc})",
                )
            return {
                "protocol": PROTOCOL,
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "model": resolved_model,
                "base_url": active_url,
            }

    if direct_v1_fallback:
        res = _direct_loopback_chat(active_url, resolved_model, prompt, timeout=timeout_s)
        if not res.get("ok") and trit_mcp_fallback and mcp_spec is not None:
            return _run_trit_mcp_direct(
                prompt=prompt,
                mcp_spec=mcp_spec,
                fallback_reason=f"direct_v1 error ({res.get('error')})",
            )
        res["protocol"] = PROTOCOL
        res["model"] = resolved_model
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

    m_none, r_none = resolve_installed_model("qwen3.5:9b", [], strict_model=False)
    assert m_none is None and r_none == "no_local_models_loaded"
    m_var, r_var = resolve_installed_model("qwen3.5:9b", ["qwen3.5:9b-q4_K_M"], strict_model=True)
    assert m_var == "qwen3.5:9b-q4_K_M" and r_var == "variant_match"
    m_sub, _ = resolve_installed_model("qwen3.5:9b", ["gemma4:12b"], strict_model=False)
    assert m_sub == "gemma4:12b"
    m_strict, _ = resolve_installed_model("qwen3.5:9b", ["gemma4:12b"], strict_model=True)
    assert m_strict is None

    dead_loopback = "http://127.0.0.1:65530/v1"
    _saved_ws_env = {k: os.environ.get(k) for k in ("JUNIORCLOUD_WORKSPACE", "JUNIORCLOUD")}
    os.environ["JUNIORCLOUD_WORKSPACE"] = str(Path(__file__).resolve().parents[2])
    os.environ.pop("JUNIORCLOUD", None)
    try:
        fb = asyncio.run(
            run_agent(
                prompt="Audit git status",
                model="qwen3.5:9b",
                base_url=dead_loopback,
                autostart_ollama=False,
                trit_mcp_fallback=True,
            )
        )
        strict_fail = asyncio.run(
            run_agent(
                prompt="Audit git status",
                model="qwen3.5:9b",
                base_url=dead_loopback,
                autostart_ollama=False,
                trit_mcp_fallback=False,
            )
        )
        st = sdk_status(DEFAULT_OLLAMA_BASE_URL)
    finally:
        for _k, _v in _saved_ws_env.items():
            if _v is None:
                os.environ.pop(_k, None)
            else:
                os.environ[_k] = _v

    assert fb["ok"] is True and fb["backend"] == "trit_mcp_c11_neon_fallback"
    assert fb["protocol"] == PROTOCOL and RATE == 0.05
    assert isinstance(fb["text"], str) and "### [" in fb["text"]
    assert "model_pull=False" in fb["fallback_notice"]
    assert strict_fail["ok"] is False and strict_fail["error"] == "loopback_llm_unavailable"
    assert st["model_pull"] is False
    assert st["trit_mcp_stdio"] is not None
    _mcp_args = list(st["trit_mcp_stdio"].get("args", []))
    _mcp_ws = st["trit_mcp_stdio"].get("workspace")
    assert ("--workspace" in _mcp_args) or bool(_mcp_ws), "missing trit_mcp_stdio workspace"

    note = (
        f"receipt: ports/agent/agy_local selftest | catalog={len(MODEL_CATALOG)} "
        f"| qwen12b_rejected=true | preflight_and_trit_fallback=true | sdk_installed={st['sdk_installed']} | rate={RATE}"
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
        "preflight_and_trit_fallback_verified": True,
        "models_16gb": sorted(MODEL_CATALOG.keys()),
        "sdk_installed": st["sdk_installed"],
        "trit_mcp_ready": st["trit_mcp_stdio"] is not None,
        "model_pull": MODEL_PULL,
        "note": note,
        "close": h.hexdigest()[:16],
    }


def gaia_receipt(signal: str = "agy_local local agent loopback trit MCP wrapper",
                 prev: str = "0" * 16) -> Dict[str, Any]:
    """Canonical Gaia bridge receipt (additive; no existing behavior changed).

    Deterministic pass per ports/workflows/tri_pack_bridge.py:
    text_to_fieldcore_vec -> Winsor-P95 junior_absmean I2_S pack ->
    canonical_close(prev, pack_hex, structured note). Protocol
    goldend-osai-omega/1, rate 0.05, loopback only; flags
    mint/socket/fetch/model_pull/ue5_launch stay False (hash-seal only,
    no network, no model pull, no UE5 launch).
    """
    from pathlib import Path as _Path

    _root = str(_Path(__file__).resolve().parents[2])
    if _root not in sys.path:
        sys.path.insert(0, _root)
    from brain.gaia_bus import (  # noqa: E402
        BIND_HOST as _BIND_HOST,
        FLAGS as _FLAGS,
        PROTOCOL as _PROTOCOL,
        RATE as _RATE,
        canonical_close,
        junior_absmean,
        text_to_fieldcore_vec,
    )

    assert _PROTOCOL == "goldend-osai-omega/1" and _RATE == 0.05
    assert _BIND_HOST == "127.0.0.1"
    pack = junior_absmean(text_to_fieldcore_vec(signal))
    note = (f"gaia_receipt agy_local i2s={pack['i2s_hex']} "
            f"active={pack['active']}/{pack['n']} rate={_RATE}")
    assert len(note) >= 12
    flags = {k: _FLAGS[k] for k in
             ("mint", "socket", "fetch", "model_pull", "ue5_launch")}
    assert all(v is False for v in flags.values())
    return {
        "protocol": _PROTOCOL,
        "module": "agy_local",
        "rate": _RATE,
        "bind_host": _BIND_HOST,
        "flags": flags,
        "pack": {"i2s_hex": pack["i2s_hex"], "scale": pack["scale"],
                 "energy": pack["energy"], "active": pack["active"],
                 "n": pack["n"], "tier": pack["tier"]},
        "prev": prev,
        "note": note,
        "close": canonical_close(prev, pack["i2s_hex"], note),
    }


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        print(json.dumps(selftest(), indent=2))
    else:
        print(json.dumps(sdk_status(), indent=2))
