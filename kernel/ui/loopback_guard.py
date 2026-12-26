#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Loopback request guard for JuniorHome OS HTTP surfaces (127.0.0.1 only).

Binding to 127.0.0.1 stops remote hosts, but a browser on the same machine can
still be steered at a loopback port by any website:

  * DNS rebinding  -> attacker hostname resolves to 127.0.0.1, browser sends
                      ``Host: attacker.example:8765`` and treats the API as same-origin.
  * Cross-site POST -> ``text/plain`` / form posts skip CORS preflight and reach
                      mutating endpoints (``/api/mce/tripack``, ``/api/agent/calc``).

This module evaluates every request before dispatch:

  1. ``Host`` hostname must be a loopback literal (``127.0.0.1``, ``localhost``, ``::1``).
  2. ``Origin`` (when a browser sends one) must be ``http://<loopback>:<bound port>``;
     the opaque ``null`` origin is refused.
  3. ``Sec-Fetch-Site`` of ``cross-site`` / ``same-site`` is refused for API paths
     (top-level navigation to ``/`` stays allowed).
  4. Unsafe methods must carry ``Content-Type: application/json`` (forces preflight)
     and a ``Content-Length`` within ``MAX_BODY_BYTES``.
  5. Responses carry a strict offline CSP (``connect-src 'self'``) + nosniff/frame headers.

Non-browser clients (curl, http.client, juniorctl) send no ``Origin`` and pass.
Stdlib only, Python 3.9+, zero sockets in ``--selftest``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple
from urllib.parse import urlparse

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from brain.gaia_bus import BIND_HOST, PROTOCOL, RATE, canonical_close  # noqa: E402

LOOPBACK_HOSTNAMES = frozenset({"127.0.0.1", "localhost", "::1"})
SAFE_METHODS = frozenset({"GET", "HEAD"})
UNSAFE_METHODS = frozenset({"POST"})
ALLOWED_FETCH_SITES = frozenset({"same-origin", "none"})
MAX_BODY_BYTES = 131072
PREV_TIP = "65c81e8"

# connect-src 'self' keeps the Desktop UI from exfiltrating to any external host.
CONTENT_SECURITY_POLICY = (
    "default-src 'self'; "
    "script-src 'self' 'unsafe-inline'; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data:; "
    "connect-src 'self'; "
    "object-src 'none'; "
    "base-uri 'none'; "
    "form-action 'self'; "
    "frame-ancestors 'none'"
)

SECURITY_HEADERS: Tuple[Tuple[str, str], ...] = (
    ("Content-Security-Policy", CONTENT_SECURITY_POLICY),
    ("X-Content-Type-Options", "nosniff"),
    ("X-Frame-Options", "DENY"),
    ("Referrer-Policy", "no-referrer"),
    ("Cross-Origin-Opener-Policy", "same-origin"),
    ("Cross-Origin-Resource-Policy", "same-origin"),
    ("Permissions-Policy", "camera=(), microphone=(), geolocation=(), usb=(), serial=()"),
)

_I2S_ENC = {0: 0b00, 1: 0b01, -1: 0b10}


def _header(headers: Mapping[str, str], name: str) -> Optional[str]:
    """Case-insensitive header lookup that works for dicts and http.client.HTTPMessage."""
    getter = getattr(headers, "get", None)
    if getter is not None:
        val = getter(name)
        if val is not None:
            return str(val)
    low = name.lower()
    for key, val in dict(headers).items():
        if str(key).lower() == low:
            return str(val)
    return None


def parse_host_header(value: Optional[str]) -> Tuple[str, Optional[int]]:
    """Split ``Host`` into (hostname, port). Handles bracketed IPv6 (``[::1]:8765``)."""
    raw = (value or "").strip().lower()
    if not raw:
        return "", None
    if raw.startswith("["):
        end = raw.find("]")
        if end < 0:
            return "", None
        host = raw[1:end]
        rest = raw[end + 1:]
        port = int(rest[1:]) if rest.startswith(":") and rest[1:].isdigit() else None
        return host, port
    if raw.count(":") == 1:
        host, _, port_s = raw.partition(":")
        return host, (int(port_s) if port_s.isdigit() else None)
    return raw, None


def host_allowed(value: Optional[str]) -> bool:
    host, _ = parse_host_header(value)
    return host in LOOPBACK_HOSTNAMES


def origin_allowed(origin: Optional[str], bound_port: Optional[int] = None) -> bool:
    """No Origin (non-browser client) passes; otherwise http://<loopback>[:bound_port] only."""
    if origin is None or origin == "":
        return True
    if origin.strip().lower() == "null":
        return False
    parsed = urlparse(origin.strip())
    if parsed.scheme != "http":
        return False
    if (parsed.hostname or "").lower() not in LOOPBACK_HOSTNAMES:
        return False
    if bound_port is not None:
        try:
            port = parsed.port or 80
        except ValueError:
            return False
        if port != int(bound_port):
            return False
    return True


def evaluate_request(
    method: str,
    path: str,
    headers: Mapping[str, str],
    bound_port: Optional[int] = None,
) -> Dict[str, Any]:
    """Return a verdict dict: ``allowed``, ``status``, ``reason`` and per-check booleans."""
    method = (method or "").upper()
    clean_path = (path or "/").split("?", 1)[0]
    is_api = clean_path.startswith("/api/")
    origin = _header(headers, "Origin")
    fetch_site = (_header(headers, "Sec-Fetch-Site") or "").strip().lower() or None
    ctype = (_header(headers, "Content-Type") or "").split(";", 1)[0].strip().lower()
    clen_raw = _header(headers, "Content-Length")

    checks: Dict[str, bool] = {
        "method_allowed": method in SAFE_METHODS or method in UNSAFE_METHODS,
        "host_loopback": host_allowed(_header(headers, "Host")),
        "origin_loopback": origin_allowed(origin, bound_port),
        "fetch_site_ok": True,
        "json_body": True,
        "body_cap": True,
    }
    if fetch_site is not None and fetch_site not in ALLOWED_FETCH_SITES:
        # Allow a user clicking a link to the Desktop shell; never to the API.
        checks["fetch_site_ok"] = not is_api and method in SAFE_METHODS
    if method in UNSAFE_METHODS:
        checks["json_body"] = ctype == "application/json"
        try:
            clen = int(clen_raw) if clen_raw is not None else 0
            checks["body_cap"] = 0 <= clen <= MAX_BODY_BYTES
        except ValueError:
            checks["body_cap"] = False

    order = (
        ("method_allowed", 405, "method_not_allowed"),
        ("host_loopback", 403, "forbidden_non_loopback_host"),
        ("origin_loopback", 403, "forbidden_cross_origin"),
        ("fetch_site_ok", 403, "forbidden_cross_site_fetch"),
        ("body_cap", 413, "payload_too_large"),
        ("json_body", 415, "unsupported_media_type_json_required"),
    )
    for key, status, reason in order:
        if not checks[key]:
            return {"allowed": False, "status": status, "reason": reason, "checks": checks}
    return {"allowed": True, "status": 200, "reason": "ok", "checks": checks}


def security_headers() -> List[Tuple[str, str]]:
    return list(SECURITY_HEADERS)


def describe() -> Dict[str, Any]:
    """Static posture of the guard (served by the Desktop API)."""
    return {
        "protocol": PROTOCOL,
        "bind": BIND_HOST,
        "loopback_hostnames": sorted(LOOPBACK_HOSTNAMES),
        "dns_rebinding_guard": True,
        "csrf_guard": "origin+sec-fetch-site+json-content-type",
        "max_body_bytes": MAX_BODY_BYTES,
        "csp_connect_src": "'self'",
        "headers": [k for k, _ in SECURITY_HEADERS],
        "rate": RATE,
    }


def _pack_trits(trits: List[int]) -> str:
    out = bytearray()
    for i in range(0, len(trits), 4):
        b = 0
        for j, t in enumerate(trits[i:i + 4]):
            b |= _I2S_ENC[t] << (2 * j)
        out.append(b)
    return out.hex()


SELFTEST_CASES: Tuple[Tuple[str, str, str, Dict[str, str], int], ...] = (
    # (label, method, path, headers, expected_status)
    ("cli_get_status", "GET", "/api/audit/status", {"Host": "127.0.0.1:8765"}, 200),
    ("ui_same_origin_post", "POST", "/api/agent/calc",
     {"Host": "127.0.0.1:8765", "Origin": "http://127.0.0.1:8765", "Sec-Fetch-Site": "same-origin",
      "Content-Type": "application/json", "Content-Length": "2"}, 200),
    ("localhost_alias", "GET", "/api/mce/status", {"Host": "localhost:8765"}, 200),
    ("ipv6_loopback", "GET", "/", {"Host": "[::1]:8765"}, 200),
    ("dns_rebind_host", "GET", "/api/audit/status", {"Host": "rebind.attacker.example:8765"}, 403),
    ("missing_host", "GET", "/api/audit/status", {}, 403),
    ("cross_origin_post", "POST", "/api/mce/tripack",
     {"Host": "127.0.0.1:8765", "Origin": "https://evil.example", "Content-Type": "application/json",
      "Content-Length": "2"}, 403),
    ("null_origin_post", "POST", "/api/mcp",
     {"Host": "127.0.0.1:8765", "Origin": "null", "Content-Type": "application/json", "Content-Length": "2"}, 403),
    ("other_loopback_port_origin", "POST", "/api/agent/calc",
     {"Host": "127.0.0.1:8765", "Origin": "http://127.0.0.1:8000", "Content-Type": "application/json",
      "Content-Length": "2"}, 403),
    ("cross_site_fetch_api", "GET", "/api/registry/pins",
     {"Host": "127.0.0.1:8765", "Sec-Fetch-Site": "cross-site"}, 403),
    ("cross_site_navigate_shell", "GET", "/", {"Host": "127.0.0.1:8765", "Sec-Fetch-Site": "cross-site"}, 200),
    ("text_plain_csrf", "POST", "/api/mce/tripack",
     {"Host": "127.0.0.1:8765", "Content-Type": "text/plain", "Content-Length": "2"}, 415),
    ("form_csrf", "POST", "/api/infer/sandbox",
     {"Host": "127.0.0.1:8765", "Content-Type": "application/x-www-form-urlencoded", "Content-Length": "9"}, 415),
    ("oversized_body", "POST", "/api/mcp",
     {"Host": "127.0.0.1:8765", "Content-Type": "application/json", "Content-Length": str(MAX_BODY_BYTES + 1)}, 413),
    ("bad_content_length", "POST", "/api/mcp",
     {"Host": "127.0.0.1:8765", "Content-Type": "application/json", "Content-Length": "abc"}, 413),
    ("put_method", "PUT", "/api/mcp", {"Host": "127.0.0.1:8765"}, 405),
    ("json_with_charset", "POST", "/api/infer/sandbox",
     {"Host": "127.0.0.1:8765", "Content-Type": "application/json; charset=utf-8", "Content-Length": "2"}, 200),
)


def run_selftest() -> Dict[str, Any]:
    results = []
    trits: List[int] = []
    for label, method, path, headers, expected in SELFTEST_CASES:
        verdict = evaluate_request(method, path, headers, bound_port=8765)
        assert verdict["status"] == expected, f"{label}: expected {expected}, got {verdict}"
        results.append({"case": label, "status": verdict["status"], "reason": verdict["reason"]})
        trits.append(1 if verdict["allowed"] else -1)
    assert parse_host_header("[::1]:8765") == ("::1", 8765)
    assert parse_host_header("127.0.0.1") == ("127.0.0.1", None)
    hdr_names = {k for k, _ in SECURITY_HEADERS}
    assert {"Content-Security-Policy", "X-Content-Type-Options", "X-Frame-Options"} <= hdr_names
    assert "connect-src 'self'" in CONTENT_SECURITY_POLICY and "frame-ancestors 'none'" in CONTENT_SECURITY_POLICY
    allowed = sum(1 for t in trits if t == 1)
    denied = len(trits) - allowed
    pack_hex = _pack_trits(trits)
    note = (
        f"receipt: loopback_guard selftest | prev={PREV_TIP} | cases={len(trits)} allowed={allowed} denied={denied} "
        f"| dns_rebind=403 cross_origin=403 text_plain=415 oversize=413 | bind={BIND_HOST} | rate={RATE} "
        f"| socket=false model_pull=false"
    )
    return {
        "protocol": PROTOCOL,
        "selftest": "PASS",
        "cases": len(trits),
        "allowed": allowed,
        "denied": denied,
        "results": results,
        "i2s_hex": pack_hex,
        "note": note,
        "close": canonical_close(PREV_TIP, pack_hex, note),
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="JuniorHome loopback request guard (DNS-rebinding + CSRF)")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--describe", action="store_true")
    args = ap.parse_args(argv)
    if args.selftest:
        print(json.dumps(run_selftest(), indent=2))
        return 0
    print(json.dumps(describe(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
