# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Track B: local Ollama loopback sideload bridge (dry-run by default).

Stdlib only. Loopback only: the base URL host must be exactly 127.0.0.1
(default http://127.0.0.1:11434). 0.0.0.0, localhost, and remote hosts are
rejected.

Loopback sideload sequence (documented and unit-tested with a mock transport):

  1. HEAD /api/blobs/sha256:<digest>
       <digest> must be the FULL 64-hex sha256 of the local GGUF blob.
       A 16-hex close/prefix is never accepted as a blob digest.
  2. POST /api/blobs/sha256:<digest>   (body = local blob bytes)
       ONLY if step 1 returned 404 (blob missing). Skipped if HEAD returned 200.
  3. POST /api/create
       JSON body: {"model": <name>,
                   "files": {<filename>: "sha256:<digest>"},
                   "parameters": {"num_ctx": <num_ctx>, "temperature": 0},
                   "stream": false}

Hard guard: /api/pull is NEVER called (model_pull: False). Any request path
containing "/api/pull" raises ValueError before any transport is invoked.

apply=False (default) returns the planned request sequence without invoking
any transport or opening any socket (dry_run: True, network_calls: 0).
Tests inject a transport(method, url, headers, body) callable, so no live
Ollama daemon is required. This module does not implement any signing or MAC.
"""
from __future__ import annotations

import json
import re
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import urlsplit

PROTOCOL = "goldend-osai-omega/1"
RATE = 0.05
BIND = "127.0.0.1"
DEFAULT_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_NUM_CTX = 2048
PULL_PATH_MARKER = "/api/pull"

Transport = Callable[[str, str, Dict[str, str], Optional[bytes]], Any]

_HEX64 = re.compile(r"^[0-9a-f]{64}$")


class LoopbackOnlyError(ValueError):
    """Raised when a base URL is not bound to 127.0.0.1."""


def require_loopback_base_url(base_url: str = DEFAULT_BASE_URL) -> str:
    """Return the normalized base URL if its host is exactly 127.0.0.1, else raise."""
    if not isinstance(base_url, str) or not base_url.strip():
        raise LoopbackOnlyError("base_url is empty")
    parts = urlsplit(base_url.strip())
    if parts.scheme != "http":
        raise LoopbackOnlyError(f"only http loopback is allowed, got scheme {parts.scheme!r}")
    if parts.username or parts.password:
        raise LoopbackOnlyError("userinfo in base_url rejected")
    if parts.hostname != BIND:
        raise LoopbackOnlyError(f"host must be exactly {BIND}, got {parts.hostname!r}")
    if PULL_PATH_MARKER in (parts.path or "").lower():
        raise ValueError("/api/pull is forbidden (model_pull: False)")
    port = parts.port
    netloc = BIND if port is None else f"{BIND}:{port}"
    return f"http://{netloc}"


def require_full_digest(digest: str) -> str:
    """Accept only a full 64-hex sha256 digest (optionally 'sha256:' prefixed)."""
    if not isinstance(digest, str):
        raise ValueError("digest must be a string")
    d = digest.strip().lower()
    if d.startswith("sha256:"):
        d = d[len("sha256:"):]
    if len(d) == 16:
        raise ValueError("16-hex truncated close/prefix rejected; blob digest must be full 64-hex sha256")
    if not _HEX64.match(d):
        raise ValueError("blob digest must be a full 64-hex sha256")
    return d


def guard_no_pull(path_or_url: str) -> None:
    """Raise ValueError if a request path or URL targets /api/pull."""
    if PULL_PATH_MARKER in str(path_or_url).lower():
        raise ValueError("/api/pull is forbidden (model_pull: False)")


def _request(method: str, base: str, path: str, body: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    guard_no_pull(path)
    headers = {"Accept": "application/json"}
    raw: Optional[bytes] = None
    if body is not None and method == "POST" and path == "/api/create":
        headers["Content-Type"] = "application/json"
        raw = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {
        "method": method,
        "path": path,
        "url": base + path,
        "headers": headers,
        "json": body,
        "body_kind": "json" if raw is not None else ("local_blob_bytes" if method == "POST" else None),
        "_raw": raw,
    }


def plan_sideload_sequence(digest: str, model: str, filename: str,
                           num_ctx: int = DEFAULT_NUM_CTX,
                           base_url: str = DEFAULT_BASE_URL,
                           blob_present: Optional[bool] = None) -> Dict[str, Any]:
    """Plan the 3-step loopback sequence. Never opens a socket."""
    base = require_loopback_base_url(base_url)
    d = require_full_digest(digest)
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model name is required")
    if not isinstance(filename, str) or not filename.strip() or "/" in filename or "\\" in filename:
        raise ValueError("filename must be a bare file name")
    if isinstance(num_ctx, bool) or not isinstance(num_ctx, int) or num_ctx <= 0:
        raise ValueError("num_ctx must be a positive integer")
    blob_path = f"/api/blobs/sha256:{d}"
    steps: List[Dict[str, Any]] = [
        dict(_request("HEAD", base, blob_path), step=1, when="always"),
    ]
    if blob_present is not True:
        steps.append(dict(_request("POST", base, blob_path), step=2,
                          when="only_if_head_404", skipped_if="head_200"))
    steps.append(dict(_request("POST", base, "/api/create", {
        "model": model,
        "files": {filename: f"sha256:{d}"},
        "parameters": {"num_ctx": int(num_ctx), "temperature": 0},
        "stream": False,
    }), step=3, when="always"))
    for s in steps:
        guard_no_pull(s["path"])
    return {
        "base_url": base,
        "digest": d,
        "digest_hex_chars": len(d),
        "blob_present": blob_present,
        "steps": steps,
    }


def _status_of(resp: Any) -> int:
    if isinstance(resp, dict):
        return int(resp.get("status", 0))
    if isinstance(resp, int):
        return resp
    return int(getattr(resp, "status", 0) or 0)


def _public(step: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in step.items() if k != "_raw"}


def _stdlib_loopback_transport(method: str, url: str, headers: Dict[str, str],
                               body: Optional[bytes]) -> Dict[str, Any]:
    """Default transport used only when apply=True and no transport is injected."""
    import urllib.error
    import urllib.request

    require_loopback_base_url(url)
    guard_no_pull(url)
    req = urllib.request.Request(url, data=body, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:  # noqa: S310 (loopback enforced)
            return {"status": int(resp.status)}
    except urllib.error.HTTPError as e:
        return {"status": int(e.code)}


def sideload_local_model(digest: str, model: str, filename: str,
                         blob_bytes: Optional[bytes] = None,
                         num_ctx: int = DEFAULT_NUM_CTX,
                         base_url: str = DEFAULT_BASE_URL,
                         apply: bool = False,
                         transport: Optional[Transport] = None) -> Dict[str, Any]:
    """Track B loopback sideload. Dry-run by default (apply=False)."""
    plan = plan_sideload_sequence(digest, model, filename, num_ctx=num_ctx, base_url=base_url)
    result: Dict[str, Any] = {
        "protocol": PROTOCOL,
        "rate": RATE,
        "bind": BIND,
        "model_pull": False,
        "pull_called": False,
        "base_url": plan["base_url"],
        "digest": plan["digest"],
        "apply_requested": bool(apply),
        "dry_run": not bool(apply),
        "network_calls": 0,
        "executed": [],
        "planned": [_public(s) for s in plan["steps"]],
        "sequence_doc": [
            "HEAD /api/blobs/sha256:<64-hex digest>",
            "POST /api/blobs/sha256:<64-hex digest> only if HEAD returned 404",
            "POST /api/create with files map, parameters.num_ctx and parameters.temperature=0",
        ],
        "ok": False,
        "status": "planned_dry_run",
    }
    if not apply:
        result["ok"] = True
        return result

    tx = transport if transport is not None else _stdlib_loopback_transport
    calls = 0

    def call(step: Dict[str, Any], body: Optional[bytes]) -> int:
        nonlocal calls
        guard_no_pull(step["path"])
        guard_no_pull(step["url"])
        require_loopback_base_url(step["url"])
        calls += 1
        resp = tx(step["method"], step["url"], dict(step["headers"]), body)
        status = _status_of(resp)
        result["executed"].append({"method": step["method"], "path": step["path"], "status": status})
        return status

    head, *rest = plan["steps"]
    head_status = call(head, None)
    if head_status == 200:
        blob_present = True
    elif head_status == 404:
        blob_present = False
    else:
        result.update({"status": "head_unexpected_status", "network_calls": calls})
        return result
    result["blob_present"] = blob_present

    create_step = rest[-1]
    if not blob_present:
        if blob_bytes is None:
            result.update({"status": "blob_missing_and_no_local_bytes", "network_calls": calls})
            return result
        post_blob = rest[0]
        st = call(post_blob, bytes(blob_bytes))
        if st not in (200, 201):
            result.update({"status": "blob_upload_failed", "network_calls": calls})
            return result
    st = call(create_step, create_step["_raw"])
    result["network_calls"] = calls
    result["ok"] = st == 200
    result["status"] = "created" if st == 200 else "create_failed"
    return result
