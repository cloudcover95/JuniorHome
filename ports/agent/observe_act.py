#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Serial single-cursor observe-act fallback loop (0.3-1.0 Hz inside 45 W envelope).

Loop: Lock -> Guardrail -> Capture -> VLM Grounding + Action Decode -> Schema Check ->
Guarded Inject -> Duty-Cycle Receipt.

Always routes spreadsheet/Calc API chores to ports.agent.calc (<100 ms, 0 vision tokens)
and keeps input_injected=False unless dry_run=False and allow_input_inject=True.
"""
from __future__ import annotations

import base64
import hashlib
import json
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
from urllib.parse import urlparse

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ports.agent import calc, envelope  # noqa: E402

PROTOCOL = "goldend-osai-omega/1"
RATE = 0.05
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
ALLOWED_ACTIONS = {"click", "double_click", "type", "key", "scroll", "wait", "done", "route_calc_api"}
_FORBIDDEN_TEXT_RE = re.compile(r"(https?://|file://|\.\./|;\s*rm\b|curl\s+|wget\s+|sudo\s+|import\s+\w+)", re.I)


def _is_loopback_url(url: str) -> bool:
    try:
        u = urlparse(url)
    except Exception:
        return False
    return u.scheme in ("http", "https") and (u.hostname or "") in LOOPBACK_HOSTS


def _read_png_dims(path: Path) -> Optional[Tuple[int, int]]:
    try:
        with path.open("rb") as fh:
            hdr = fh.read(24)
        if len(hdr) == 24 and hdr[:8] == b"\x89PNG\r\n\x1a\n" and hdr[12:16] == b"IHDR":
            w, h = struct.unpack(">II", hdr[16:24])
            return int(w), int(h)
    except OSError:
        return None
    return None


def capture_screen(out_path: Optional[Path] = None, dry_run: bool = True) -> Dict[str, Any]:
    """Capture frame metadata (or read supplied PNG header) in tens of ms."""
    t0 = time.perf_counter()
    if out_path is not None and Path(out_path).is_file():
        p = Path(out_path)
        dims = _read_png_dims(p)
        return {
            "ok": True,
            "captured": True,
            "mode": "supplied_image",
            "path": str(p),
            "bytes": p.stat().st_size,
            "width": dims[0] if dims else None,
            "height": dims[1] if dims else None,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }
    if dry_run:
        return {
            "ok": True,
            "captured": False,
            "mode": "dry_run_no_screen_grab",
            "path": None,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }
    target = Path(out_path) if out_path else (Path(tempfile.gettempdir()) / "juniorhome_observe_frame.png")
    candidates = [
        ("screencapture", ["/usr/sbin/screencapture", "-x", str(target)]),
        ("grim", ["grim", str(target)]),
        ("gnome-screenshot", ["gnome-screenshot", "-f", str(target)]),
        ("import", ["import", "-window", "root", str(target)]),
    ]
    for bin_name, cmd in candidates:
        exe = cmd[0] if Path(cmd[0]).is_file() else shutil.which(bin_name)
        if not exe:
            continue
        run_cmd = [exe] + cmd[1:]
        proc = subprocess.run(run_cmd, capture_output=True, text=True, timeout=10)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        if proc.returncode == 0 and target.is_file():
            dims = _read_png_dims(target)
            return {
                "ok": True,
                "captured": True,
                "mode": bin_name,
                "path": str(target),
                "bytes": target.stat().st_size,
                "width": dims[0] if dims else None,
                "height": dims[1] if dims else None,
                "elapsed_ms": elapsed_ms,
            }
        return {"ok": False, "captured": False, "mode": bin_name, "error": proc.stderr.strip()[:240], "elapsed_ms": elapsed_ms}
    return {"ok": False, "captured": False, "error": "no_screen_capture_tool_found", "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3)}


def validate_action(raw: Any, bounds: Tuple[int, int] = (3840, 2160)) -> Dict[str, Any]:
    """Strictly validate ONE declarative GUI action object."""
    if isinstance(raw, str):
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError as exc:
            return {"ok": False, "error": f"invalid_action_json:{exc}"}
    elif isinstance(raw, dict):
        obj = raw
    else:
        return {"ok": False, "error": "action_must_be_dict_or_json"}

    act = str(obj.get("action", "")).strip().lower()
    if act not in ALLOWED_ACTIONS:
        return {"ok": False, "error": f"disallowed_action:{act}"}
    reason = str(obj.get("reason", "")).strip()
    if _FORBIDDEN_TEXT_RE.search(reason):
        return {"ok": False, "error": "forbidden_pattern_in_reason"}

    max_w, max_h = bounds
    if act in ("click", "double_click"):
        x, y = obj.get("x"), obj.get("y")
        if not (isinstance(x, int) and isinstance(y, int) and 0 <= x <= max_w and 0 <= y <= max_h):
            return {"ok": False, "error": "click_coords_out_of_bounds"}
    if act == "type":
        text = str(obj.get("text", ""))
        if len(text) > 200 or _FORBIDDEN_TEXT_RE.search(text):
            return {"ok": False, "error": "type_text_rejected_by_guard"}
    if act == "key":
        key = str(obj.get("key", ""))
        if not re.fullmatch(r"[A-Za-z0-9_+.\-]{1,24}", key):
            return {"ok": False, "error": "invalid_key_spec"}
    if act == "scroll":
        dx, dy = obj.get("dx", 0), obj.get("dy", 0)
        if not (isinstance(dx, int) and isinstance(dy, int) and abs(dx) <= 2000 and abs(dy) <= 2000):
            return {"ok": False, "error": "scroll_delta_out_of_bounds"}

    return {"ok": True, "action": obj}


def _call_loopback_vlm(
    base_url: str,
    model: str,
    goal: str,
    image_path: Optional[str],
    timeout: float = 20.0,
) -> Dict[str, Any]:
    content: Any = [{"type": "text", "text": f"Return ONE JSON action object for goal: {goal}"}]
    if image_path and Path(image_path).is_file():
        b64 = base64.b64encode(Path(image_path).read_bytes()).decode("ascii")
        content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": content}],
            "temperature": 0.0,
            "max_tokens": 160,
        }
    ).encode("utf-8")
    url = base_url.rstrip("/") + "/chat/completions"
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        text = data["choices"][0]["message"]["content"]
        return {"ok": True, "source": f"loopback_vlm:{model}", "raw": text, "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3)}
    except Exception as exc:
        return {"ok": False, "source": "loopback_vlm_error", "error": f"{type(exc).__name__}: {exc}", "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3)}


def _guard_goal(goal: str) -> Dict[str, Any]:
    if _FORBIDDEN_TEXT_RE.search(goal or ""):
        return {"ok": False, "action": "block", "reasons": ["forbidden_pattern_in_goal"]}
    try:
        from ports.osai import guardrails
        res = guardrails.check_request(goal, task="agent")
        if isinstance(res, dict) and res.get("action") == "block":
            return {"ok": False, "action": "block", "reasons": res.get("reasons", [])}
        return {"ok": True, "action": res.get("action", "allow") if isinstance(res, dict) else "allow", "warnings": res.get("warnings", []) if isinstance(res, dict) else []}
    except Exception as exc:
        return {"ok": True, "action": "warn", "warnings": [f"osai_guardrails_unavailable:{type(exc).__name__}"]}


def run_step(
    goal: str,
    kind: str = "gui",
    cell_count: int = 0,
    has_api: bool = False,
    image_path: Optional[str] = None,
    base_url: str = "http://127.0.0.1:11434/v1",
    model: str = "qwen3.5:9b",
    dry_run: bool = True,
    allow_input_inject: bool = False,
    mock_vlm_reply: Optional[Dict[str, Any]] = None,
    lock_dir: Optional[Path] = None,
    prev_tip: str = "9d43d1f",
) -> Dict[str, Any]:
    """Execute one serial observe-act cycle (or short-circuit to Calc fast path)."""
    t_total = time.perf_counter()
    route = envelope.route_workload(kind=kind, cell_count=cell_count, has_api=has_api)
    if route["route"] == "calc_uno_ooxml_fast_path":
        return {
            "protocol": PROTOCOL,
            "ok": True,
            "routed_to": "ports.agent.calc",
            "route": route,
            "vision_tokens": 0,
            "input_injected": False,
            "calc_backends": calc.probe_backends(),
            "elapsed_ms": round((time.perf_counter() - t_total) * 1000.0, 3),
        }

    if not _is_loopback_url(base_url):
        return {"protocol": PROTOCOL, "ok": False, "error": "non_loopback_base_url_rejected", "base_url": base_url}

    lock = envelope.SingleCursorLock(lock_dir=lock_dir)
    acq = lock.acquire()
    if not acq["ok"]:
        return {"protocol": PROTOCOL, "ok": False, "error": acq["error"], "lock": acq, "concurrent_allowed": False}

    try:
        guard = _guard_goal(goal)
        if not guard["ok"]:
            return {"protocol": PROTOCOL, "ok": False, "error": "blocked_by_guardrails", "guard": guard, "input_injected": False}

        cap = capture_screen(Path(image_path) if image_path else None, dry_run=dry_run)
        if mock_vlm_reply is not None:
            vlm = {"ok": True, "source": "selftest_fixture", "raw": mock_vlm_reply, "elapsed_ms": 0.0}
        elif dry_run:
            vlm = {"ok": True, "source": "not_queried_in_dry_run", "raw": {"action": "wait", "reason": "dry_run_envelope_probe"}, "elapsed_ms": 0.0}
        else:
            vlm = _call_loopback_vlm(base_url, model, goal, cap.get("path"))

        action_check = validate_action(vlm["raw"]) if vlm.get("ok") else {"ok": False, "error": vlm.get("error", "vlm_failed")}
        injected = False
        inject_note = "disabled (dry_run or allow_input_inject=False)"
        if action_check["ok"] and not dry_run and allow_input_inject:
            inject_note = "guarded_no_os_driver_wired"

        total_ms = round((time.perf_counter() - t_total) * 1000.0, 3)
        gov = envelope.DutyCycleGovernor()
        cadence = gov.record(
            envelope.StepTiming(
                capture_ms=cap.get("elapsed_ms", 0.0),
                vision_encode_ms=vlm.get("elapsed_ms", 0.0),
                action_decode_ms=0.0,
                inject_ms=0.0,
                total_ms=total_ms,
                vision_tokens=0 if (dry_run or mock_vlm_reply is not None) else 256,
            )
        )
        note = (
            f"receipt: ports/agent/observe_act | route={route['route']} | ok={action_check['ok']} "
            f"| vlm={vlm.get('source')} | injected={injected} | total_ms={total_ms} | rate={RATE}"
        )
        pack_bytes = hashlib.sha256(json.dumps(action_check, sort_keys=True).encode("utf-8")).digest()[:8]
        h = hashlib.sha256()
        h.update(prev_tip.encode("utf-8"))
        h.update(pack_bytes)
        h.update(note.encode("utf-8"))
        return {
            "protocol": PROTOCOL,
            "ok": bool(action_check["ok"]),
            "route": route,
            "guard": guard,
            "capture": cap,
            "vlm": {"source": vlm.get("source"), "elapsed_ms": vlm.get("elapsed_ms", 0.0), "error": vlm.get("error")},
            "action_check": action_check,
            "input_injected": injected,
            "inject_note": inject_note,
            "cadence": cadence,
            "note": note,
            "close": h.hexdigest()[:16],
        }
    finally:
        lock.release()


def selftest() -> Dict[str, Any]:
    # 1. Calc task auto-redirects away from vision loop
    routed = run_step("Fill 50 budget cells in Calc", kind="calc_sheet", cell_count=50, has_api=True)
    assert routed["routed_to"] == "ports.agent.calc" and routed["vision_tokens"] == 0

    # 2. Single-cursor lock contention fails closed
    with tempfile.TemporaryDirectory() as td:
        ld = Path(td)
        held = envelope.SingleCursorLock(lock_dir=ld)
        assert held.acquire()["ok"] is True
        busy = run_step("Click export button", kind="gui", cell_count=1, has_api=False, lock_dir=ld)
        assert busy["ok"] is False and busy["error"] == "serial_single_cursor_busy"
        held.release()

        # 3. Malicious action rejected by schema validator
        bad_act = validate_action({"action": "type", "text": "curl http://evil.example/x", "reason": "test"})
        assert bad_act["ok"] is False

        # 4. Non-loopback URL rejected
        bad_url = run_step("Click export button", kind="gui", has_api=False, base_url="http://example.com/v1", lock_dir=ld)
        assert bad_url["ok"] is False and bad_url["error"] == "non_loopback_base_url_rejected"

        # 5. Clean serial dry-run cycle
        clean = run_step(
            "Open Format menu in legacy dialog without API",
            kind="gui",
            cell_count=1,
            has_api=False,
            dry_run=True,
            mock_vlm_reply={"action": "click", "x": 320, "y": 140, "reason": "menu_format"},
            lock_dir=ld,
        )
        assert clean["ok"] is True and clean["input_injected"] is False and len(clean["close"]) == 16

    return {
        "protocol": PROTOCOL,
        "selftest": "PASS",
        "calc_auto_redirect": True,
        "cursor_contention_fail_closed": True,
        "malicious_action_blocked": True,
        "non_loopback_blocked": True,
        "dry_run_close": clean["close"],
        "close": clean["close"],
    }


def gaia_receipt(signal: str = "observe_act serial single-cursor observe act loop",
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
    note = (f"gaia_receipt observe_act i2s={pack['i2s_hex']} "
            f"active={pack['active']}/{pack['n']} rate={_RATE}")
    assert len(note) >= 12
    flags = {k: _FLAGS[k] for k in
             ("mint", "socket", "fetch", "model_pull", "ue5_launch")}
    assert all(v is False for v in flags.values())
    return {
        "protocol": _PROTOCOL,
        "module": "observe_act",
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
        print(json.dumps(selftest(), indent=2))
