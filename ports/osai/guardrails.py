"""Guardrail checks for the native app: text requests and structured model output.

Text requests go through JuniorLLM's own guardrails (agent/guardrails.py scan_prompt,
junior_aie/guard_mw.py apply, adaptations/fable/safety/classifier.py).

Structured output is for a local model asked to build scene modules (scene /
viewport traits, source repo FrameForge) as
declarative JSON. It must be JSON only (no code), match the scene source repo's own
validators in python/frameforge/schema.py, stay within the attribute bounds in
python/frameforge/bounds_audit.py, and contain no paths, URLs, commands or code.
Nothing here executes model output or writes files.

Protocol: goldend-osai-omega/1
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

from . import config
from . import prompts

MAX_OUTPUT_BYTES = 256 * 1024
MAX_DEPTH = 12
MAX_ITEMS = 5000

KINDS = ("fighter", "stage", "moveset", "module")
FENCE = chr(96) * 3

_CODE_PATTERNS = [
    (re.compile(re.escape(FENCE)), "code_fence"),
    (re.compile(r"<\s*script", re.I), "script_tag"),
    (re.compile(r"\b(?:import\s+\w+|from\s+\w+\s+import)\b"), "python_import"),
    (re.compile(r"\b(?:eval|exec|compile|__import__|subprocess|os\.system|popen)\s*\(", re.I), "code_call"),
    (re.compile(r"\b(?:bash|zsh|curl|wget|sudo|chmod)\b|\brm\s+-rf\b"), "shell_command"),
    (re.compile(r"(?:^|[\s\"'])(?:/etc/|/home/|/root/|~/|\.\./)"), "filesystem_path"),
    (re.compile(r"\b(?:https?|file|ftp)://", re.I), "url"),
    (re.compile(r"\b(?:powershell|cmd\.exe)\b", re.I), "shell_command"),
]
_SECRET_KEY = re.compile(r"\b(?:api[_-]?key|secret|password|passwd|token|private[_-]?key)\b", re.I)
_SECRET_VALUE = re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")
_ALLOWED_ID = re.compile(r"^[a-z0-9][a-z0-9_\-]{0,63}$")


def check_request(text: str, task: str = "chat") -> dict:
    """Check a user's text request with JuniorLLM's guardrails before it goes to a model."""
    text = "" if text is None else str(text)
    rl = prompts.rails(text, task)
    reasons, warnings = [], []
    sp = rl.get("scan_prompt")
    if isinstance(sp, dict) and "error" not in sp:
        if sp.get("ok") is False:
            reasons += list(sp.get("reasons", []))
    else:
        warnings.append("JuniorLLM scan_prompt unavailable")
    sc = rl.get("safety_classifier")
    if isinstance(sc, dict) and "error" not in sc:
        if sc.get("action") == "refuse":
            reasons.append("safety_refuse: " + str(sc.get("reason")))
        elif sc.get("action") == "fallback":
            warnings.append("safety_fallback: " + str(sc.get("reason")))
    else:
        warnings.append("JuniorLLM safety classifier unavailable")
    gm = rl.get("guard_mw")
    redacted = gm.get("text", text) if isinstance(gm, dict) and "error" not in gm else text
    if isinstance(gm, dict) and "pii_redacted" in (gm.get("reasons") or []):
        warnings.append("pii_redacted")
    return {"protocol": config.PROTOCOL, "ok": not reasons, "action": "block" if reasons else ("warn" if warnings else "allow"),
            "reasons": reasons, "warnings": warnings, "redacted_text": redacted, "rails": rl,
            "sources": ["JuniorLLM agent/guardrails.py scan_prompt", "JuniorLLM junior_aie/guard_mw.py apply",
                        "JuniorLLM adaptations/fable/safety/classifier.py"]}


def _scan_text(s: str, path: str, hits: list):
    for pat, rule in _CODE_PATTERNS:
        if pat.search(s):
            hits.append({"path": path, "rule": rule})
    if _SECRET_VALUE.search(s):
        hits.append({"path": path, "rule": "private_key"})


def _scan_strings(obj, path="$", depth=0, hits=None, count=None):
    hits = [] if hits is None else hits
    count = [0] if count is None else count
    if depth > MAX_DEPTH:
        hits.append({"path": path, "rule": "too_deep"})
        return hits
    if isinstance(obj, dict):
        for k, v in obj.items():
            count[0] += 1
            _scan_text(str(k), path + "." + str(k), hits)
            if _SECRET_KEY.search(str(k)):
                hits.append({"path": path + "." + str(k), "rule": "credential_field"})
            _scan_strings(v, path + "." + str(k), depth + 1, hits, count)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            count[0] += 1
            _scan_strings(v, path + "[" + str(i) + "]", depth + 1, hits, count)
    elif isinstance(obj, str):
        _scan_text(obj, path, hits)
    if count[0] > MAX_ITEMS:
        hits.append({"path": path, "rule": "too_many_items"})
        count[0] = -10**9
    return hits


def _strip_fence(text: str):
    """Accept a single json code fence around the JSON; anything else stays as-is."""
    t = text.strip()
    if t.startswith(FENCE) and t.endswith(FENCE) and len(t) > 6:
        inner = t[3:-3]
        nl = inner.find("\n")
        if nl != -1 and inner[:nl].strip().lower() in ("", "json"):
            return inner[nl + 1:], True
    return t, False


_FF_VALIDATE = r"""
import sys, json
sys.path.insert(0, %r)
from python.frameforge import schema
d = json.loads(sys.stdin.read())
kind, obj = d["kind"], d["obj"]
errors = []
def one(k, o, label):
    if not isinstance(o, dict):
        errors.append(label + ": not an object"); return
    fn = {"fighter": schema.fighter, "stage": schema.stage, "moveset": schema.moveset}[k]
    errors.extend(e for e in fn(o))
def items(v):
    if isinstance(v, dict):
        return list(v.values())
    return v if isinstance(v, list) else None
if kind == "module":
    if not isinstance(obj, dict):
        errors.append("module: not an object")
    else:
        known = [k for k in ("fighters", "stages", "movesets") if k in obj]
        if not known:
            errors.append("module: needs at least one of fighters, stages, movesets")
        for key, k in (("fighters", "fighter"), ("stages", "stage"), ("movesets", "moveset")):
            if key not in obj:
                continue
            its = items(obj.get(key))
            if its is None:
                errors.append("module: " + key + " must be a list or object"); continue
            for i, it in enumerate(its):
                one(k, it, key + "[" + str(i) + "]")
else:
    one(kind, obj, kind)
print(json.dumps({"errors": errors}))
"""


def _frameforge_validate(kind: str, obj) -> dict:
    ff = config.repo_or_missing("FrameForge")
    if not (ff / "python/frameforge/schema.py").is_file():
        return {"available": False, "errors": [], "note": "scene schema (FrameForge python/frameforge/schema.py) not found; sibling repo FrameForge is missing"}
    try:
        p = subprocess.run([sys.executable, "-c", _FF_VALIDATE % str(ff)], cwd=str(ff), env=config.env(),
                           input=json.dumps({"kind": kind, "obj": obj}), capture_output=True, text=True, timeout=30)
        d = json.loads(p.stdout.strip().splitlines()[-1])
        return {"available": True, "errors": d["errors"], "source": "FrameForge python/frameforge/schema.py"}
    except Exception as e:
        return {"available": False, "errors": [], "note": type(e).__name__ + ": " + str(e)}


def _items(v):
    if isinstance(v, dict):
        return list(v.values())
    return v if isinstance(v, list) else []


def _bounds(kind: str, obj) -> list:
    """Attribute and stage bounds from the scene source repo, FrameForge python/frameforge/bounds_audit.py."""
    out = []
    fighters, stages = [], []
    if kind == "fighter":
        fighters = [obj]
    elif kind == "stage":
        stages = [obj]
    elif kind == "module" and isinstance(obj, dict):
        fighters = _items(obj.get("fighters", []))
        stages = _items(obj.get("stages", []))
    for f in fighters:
        if not isinstance(f, dict):
            continue
        a = f.get("attributes") or {}
        for key, (lo, hi) in (("weight", (50, 140)), ("gravity", (0.05, 0.40))):
            try:
                v = float(a.get(key))
            except (TypeError, ValueError):
                continue
            if not lo <= v <= hi:
                out.append(str(f.get("id", "?")) + ": " + key + " " + str(v) + " outside (" + str(lo) + ", " + str(hi) + ")")
    for s in stages:
        if not isinstance(s, dict):
            continue
        b = s.get("blastzones") or {}
        try:
            if float(b.get("right", 0)) <= float(b.get("left", 0)):
                out.append(str(s.get("id", "?")) + ": blastzone left/right inverted")
        except (TypeError, ValueError):
            out.append(str(s.get("id", "?")) + ": blastzones not numeric")
    return out


def _ids(kind: str, obj) -> list:
    out = []
    items = []
    if kind in ("fighter", "stage") and isinstance(obj, dict):
        items = [("id", obj.get("id"))]
    elif kind == "moveset" and isinstance(obj, dict):
        items = [("fighter_id", obj.get("fighter_id"))]
    elif kind == "module" and isinstance(obj, dict):
        for key in ("fighters", "stages"):
            for it in _items(obj.get(key, [])):
                if isinstance(it, dict):
                    items.append((key + ".id", it.get("id")))
        for it in _items(obj.get("movesets", [])):
            if isinstance(it, dict):
                items.append(("movesets.fighter_id", it.get("fighter_id")))
    for label, v in items:
        if v is not None and not _ALLOWED_ID.match(str(v)):
            out.append(label + " " + repr(str(v)[:40]) + " is not a simple id (lowercase letters, digits, _ or -)")
    return out


def detect_kind(obj) -> str:
    if isinstance(obj, dict):
        if any(k in obj for k in ("fighters", "stages", "movesets")):
            return "module"
        if "moves" in obj and "fighter_id" in obj:
            return "moveset"
        if "blastzones" in obj or "platforms" in obj:
            return "stage"
        if "attributes" in obj:
            return "fighter"
    return "unknown"


def check_structured_output(output, kind: str | None = None) -> dict:
    """Check model output that should be a declarative scene module (JSON only).

    output: the model's text, or an already-parsed dict.
    kind: "fighter" | "stage" | "moveset" | "module" (auto-detected when None).
    Returns {"ok", "kind", "data", "errors", "warnings", "checks", "note"}.
    """
    errors, warnings, checks = [], [], {}
    fenced = False
    if isinstance(output, (dict, list)):
        data = output
    else:
        text = "" if output is None else str(output)
        if len(text.encode("utf-8", "ignore")) > MAX_OUTPUT_BYTES:
            return {"protocol": config.PROTOCOL, "ok": False, "kind": kind, "data": None, "errors": ["output too large"], "warnings": [], "checks": {}}
        body, fenced = _strip_fence(text)
        try:
            data = json.loads(body)
        except Exception as e:
            return {"protocol": config.PROTOCOL, "ok": False, "kind": kind or "unknown", "data": None,
                    "errors": ["not valid JSON (declarative JSON only, no code or prose): " + str(e)],
                    "warnings": ["contains a code fence"] if FENCE in text else [], "checks": {"json": False}}
    checks["json"] = True
    if fenced:
        warnings.append("JSON was wrapped in a code fence; fence removed")
    if not isinstance(data, dict):
        errors.append("top level must be a JSON object")
    k = kind or detect_kind(data)
    if k not in KINDS:
        errors.append("cannot tell whether this is a fighter, stage, moveset or module")
    hits = _scan_strings(data)
    checks["content_scan"] = hits
    for h in hits:
        errors.append(h["rule"] + " at " + h["path"])
    if k in KINDS and isinstance(data, dict):
        fv = _frameforge_validate(k, data)
        checks["frameforge_schema"] = fv
        if fv.get("available"):
            errors += fv["errors"]
        else:
            errors.append("scene schema validator (FrameForge) unavailable: " + str(fv.get("note")))
        b = _bounds(k, data)
        checks["bounds"] = b
        errors += b
        ids = _ids(k, data)
        checks["ids"] = ids
        errors += ids
    rl = prompts.rails(json.dumps(data)[:20000], "chat")
    sp = rl.get("scan_prompt")
    checks["juniorllm_scan_prompt"] = sp
    if isinstance(sp, dict) and sp.get("ok") is False:
        errors += ["juniorllm " + r for r in sp.get("reasons", [])]
    return {"protocol": config.PROTOCOL, "ok": not errors, "kind": k, "data": data, "errors": errors, "warnings": warnings, "checks": checks,
            "note": "Declarative JSON only. Nothing is executed or written by this check."}


# --- Additive canonical bridge (goldend-osai-omega/1) -----------------------
# Hash-seal receipt only: mint/socket/fetch/model_pull/ue5_launch stay False,
# rate 0.05, loopback doctrine unchanged, no network, no ledger write.

def gaia_receipt(note=None, prev="0" * 16):
    """Deterministic Goldend receipt for this module via brain.gaia_bus.

    text_to_fieldcore_vec -> junior_absmean (Winsor-P95 I2_S pack) ->
    canonical_close(prev, pack_hex, structured note). prev defaults to the
    genesis tip "0" * 16; the structured note is always >= 12 chars.
    """
    import sys
    from pathlib import Path as _Path

    try:
        from brain.gaia_bus import (
            BIND_HOST, FLAGS, PROTOCOL as _PROTOCOL, RATE,
            canonical_close, junior_absmean, text_to_fieldcore_vec,
        )
    except ImportError:  # direct-script use: repo root not yet on sys.path
        _root = str(_Path(__file__).resolve().parents[2])
        if _root not in sys.path:
            sys.path.insert(0, _root)
        from brain.gaia_bus import (
            BIND_HOST, FLAGS, PROTOCOL as _PROTOCOL, RATE,
            canonical_close, junior_absmean, text_to_fieldcore_vec,
        )
    assert _PROTOCOL == "goldend-osai-omega/1" and RATE == 0.05
    assert BIND_HOST == "127.0.0.1"
    _signal = "ports.osai.guardrails text requests structured output checks protocol=goldend-osai-omega/1 rate=0.05"
    _pack = junior_absmean(text_to_fieldcore_vec(_signal))
    _note = "ports.osai.guardrails gaia_receipt i2s=" + _pack["i2s_hex"]
    if note:
        _note = _note + " " + str(note)
    assert len(_note) >= 12
    _flags = {k: FLAGS[k] for k in
              ("mint", "socket", "fetch", "model_pull", "ue5_launch")}
    assert all(v is False for v in _flags.values())
    return {
        "protocol": _PROTOCOL,
        "module": "ports.osai.guardrails",
        "rate": RATE,
        "bind_host": BIND_HOST,
        "flags": _flags,
        "prev": prev,
        "note": _note,
        "pack": {"i2s_hex": _pack["i2s_hex"], "scale": _pack["scale"],
                 "energy": _pack["energy"], "active": _pack["active"],
                 "n": _pack["n"], "tier": _pack["tier"]},
        "pack_hex": _pack["i2s_hex"],
        "close": canonical_close(prev, _pack["i2s_hex"], _note),
    }


if __name__ == "__main__" and "--selftest" in __import__("sys").argv:
    import json as _json
    print(_json.dumps({"ok": True, **gaia_receipt()}, indent=2, default=str))
