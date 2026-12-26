"""Real 6-vote Flagstaff verifier (no hardcoded PASS).

Protocol: goldend-osai-omega/1
Checks all six canonical invariants independently:
  1. protocol == 'goldend-osai-omega/1'
  2. rate == 0.05 (within 1e-9)
  3. mint is False
  4. socket is False
  5. model_pull is False
  6. bind is a loopback address ('127.0.0.1', 'localhost', or '::1')
"""
from __future__ import annotations

import math
from typing import Any

PROTOCOL_ID = "goldend-osai-omega/1"
CANONICAL_RATE = 0.05
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def default_config() -> dict[str, Any]:
    from . import gate, supervisor
    return {
        "protocol": gate.PROTOCOL,
        "rate": CANONICAL_RATE,
        "mint": gate.LOCKED.get("mint", True),
        "socket": gate.LOCKED.get("socket", True),
        "model_pull": gate.LOCKED.get("model_pull", True),
        "bind": supervisor.HOST,
    }


def evaluate(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Evaluate all 6 Flagstaff votes. Returns PASS iff all 6 checks genuinely pass."""
    cfg = default_config() if config is None else dict(config)

    proto_ok = cfg.get("protocol") == PROTOCOL_ID

    rate_val = cfg.get("rate")
    try:
        rate_f = float(rate_val)
        rate_ok = (not isinstance(rate_val, bool)) and math.isfinite(rate_f) and abs(rate_f - CANONICAL_RATE) < 1e-9
    except (TypeError, ValueError):
        rate_ok = False

    mint_ok = cfg.get("mint") is False
    socket_ok = cfg.get("socket") is False
    model_pull_ok = cfg.get("model_pull") is False
    bind_val = cfg.get("bind")
    bind_ok = isinstance(bind_val, str) and bind_val.strip() in LOOPBACK_HOSTS

    checks = [
        ("protocol", proto_ok, f"expected {PROTOCOL_ID!r}, got {cfg.get('protocol')!r}"),
        ("rate", rate_ok, f"expected {CANONICAL_RATE}, got {rate_val!r}"),
        ("mint", mint_ok, f"expected False, got {cfg.get('mint')!r}"),
        ("socket", socket_ok, f"expected False, got {cfg.get('socket')!r}"),
        ("model_pull", model_pull_ok, f"expected False, got {cfg.get('model_pull')!r}"),
        ("bind", bind_ok, f"expected loopback host, got {bind_val!r}"),
    ]
    votes = [ok for _, ok, _ in checks]
    failed = [{"check": name, "reason": msg} for name, ok, msg in checks if not ok]
    all_pass = all(votes)

    return {
        "protocol": PROTOCOL_ID,
        "votes": votes,
        "passed": sum(1 for v in votes if v),
        "total": len(votes),
        "checks": {name: ok for name, ok, _ in checks},
        "failed": failed,
        "status": "PASS" if all_pass else "FAIL",
        "ok": all_pass,
    }
