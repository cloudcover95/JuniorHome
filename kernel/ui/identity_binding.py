#!/usr/bin/env python3
"""Read-only JuniorLandSea identity binding across three surfaces.

Binds, without repairing anything:
  * canonical identity dict from bench/landsea/identity.py canonical()
    (itself read from bench/landsea/registry_entry.json),
  * kernel handshake from bench/landsea/kernel_bridge.py identity()
    (C ls_kernel_identity() string when the optional C11 accelerator is
    built, labelled Python fallback otherwise),
  * desktop mirror parsed live from ui/desktop.html on disk
    (PROBE_ONLY_IDENTITY / SLOT26_IDENTITY constant when present,
    otherwise the Sea registry_slot / sea_slot_present / slot26_present
    fields the desktop mirrors today).

One sha256 seal over the canonical JSON (full 64 hex; the existing
identity.py 16-hex close is reported separately). Drift is reported
per field (field, canonical, observed) per surface and is never
auto-repaired: this module only reads files.

Registry stays 25 modules with no sea slot; Sea stays a kernel filter
surface and registry expansion candidate (registry_slot=false).
goldend-osai-omega/1, rate 0.05, 127.0.0.1, model_pull false,
watts unmeasured, no M4 claims. Home is not a Linux kernel tree;
Land/Sea are not C kernels; C kernel is goldend only.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import sys
import threading
import tomllib
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
LANDSEA_DIR = REPO_ROOT / "bench" / "landsea"
IDENTITY_PATH = LANDSEA_DIR / "identity.py"
KERNEL_BRIDGE_PATH = LANDSEA_DIR / "kernel_bridge.py"
KERNEL_SO_PATH = LANDSEA_DIR / "kernel_c" / "liblandsea_kernel.so"
DESKTOP_HTML_PATH = REPO_ROOT / "ui" / "desktop.html"
PIN_REGISTRY_PATH = REPO_ROOT / "config" / "pin_registry.toml"

PROTOCOL = "goldend-osai-omega/1"
RATE = 0.05
BIND = "127.0.0.1"

DESKTOP_CONSTANTS = ("PROBE_ONLY_IDENTITY", "SLOT26_IDENTITY")

# Positional fields of the pipe-delimited kernel identity string
# "JuniorLandSea|no-slot|media|pin:probe-only|goldend-osai-omega/1|rate0.05|...".
_KERNEL_STRING_FIELDS = ("name", "slot", "runtime", "pin_status", "protocol", "rate")
_KERNEL_DICT_FIELDS = ("name", "slot", "registry_slot", "runtime", "pin_status", "protocol", "rate", "vehicle")

_MISSING = object()

# Serializes the kernel_handshake sys.dont_write_bytecode / sys.path / .so unlink
# critical section so concurrent GET /api/identity/status calls cannot race.
_KERNEL_HANDSHAKE_LOCK = threading.Lock()


def canonical_json(canon: Dict[str, Any]) -> str:
    return json.dumps(canon, sort_keys=True, separators=(",", ":"))


def sha256_seal(canon: Dict[str, Any]) -> str:
    return hashlib.sha256(canonical_json(canon).encode("utf-8")).hexdigest()


def _load_by_path(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _file_sha256(path: Path) -> Optional[str]:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def load_canonical() -> Tuple[Dict[str, Any], Dict[str, Any], Any]:
    """Import bench/landsea/identity.py dynamically; return (canonical, DESKTOP_MIRROR, module)."""
    mod = _load_by_path("_identity_binding_landsea_identity", IDENTITY_PATH)
    return dict(mod.canonical()), dict(getattr(mod, "DESKTOP_MIRROR", {})), mod


_KB_MODULE: Any = None


def kernel_bridge_module() -> Any:
    """Load bench/landsea/kernel_bridge.py once by path (patchable in tests)."""
    global _KB_MODULE
    if _KB_MODULE is None:
        prev_dwb = sys.dont_write_bytecode
        sys.dont_write_bytecode = True
        inserted = str(LANDSEA_DIR) not in sys.path
        if inserted:
            sys.path.insert(0, str(LANDSEA_DIR))
        try:
            _KB_MODULE = _load_by_path("_identity_binding_landsea_kernel_bridge", KERNEL_BRIDGE_PATH)
        finally:
            sys.dont_write_bytecode = prev_dwb
            if inserted:
                try:
                    sys.path.remove(str(LANDSEA_DIR))
                except ValueError:
                    pass
    return _KB_MODULE


def kernel_handshake() -> Dict[str, Any]:
    """Call the existing bench/landsea/kernel_bridge.identity() path.

    kernel_bridge builds its optional .so beside its source when absent; if this
    read-only call created that artifact it is removed again so the checkout is
    left byte-for-byte as found.
    """
    so_existed = KERNEL_SO_PATH.exists()
    prev_dwb = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    inserted = False
    if str(LANDSEA_DIR) not in sys.path:
        sys.path.insert(0, str(LANDSEA_DIR))
        inserted = True
    try:
        kb = kernel_bridge_module()
        out = dict(kb.identity())
        out["_identity_expected"] = getattr(kb, "IDENTITY_EXPECTED", None)
        return out
    finally:
        sys.dont_write_bytecode = prev_dwb
        if inserted:
            try:
                sys.path.remove(str(LANDSEA_DIR))
            except ValueError:
                pass
        if not so_existed and KERNEL_SO_PATH.exists():
            try:
                KERNEL_SO_PATH.unlink()
            except OSError:
                pass


# Additive lock wrapper: the original kernel_handshake body above runs unchanged,
# serialized by _KERNEL_HANDSHAKE_LOCK (read-only; drift is still never repaired).
_kernel_handshake_unlocked = kernel_handshake


def kernel_handshake() -> Dict[str, Any]:  # noqa: F811
    """Thread-safe entry point for the kernel handshake (see _KERNEL_HANDSHAKE_LOCK)."""
    with _KERNEL_HANDSHAKE_LOCK:
        return _kernel_handshake_unlocked()


def _parse_kernel_string(s: Optional[str]) -> Dict[str, Any]:
    if not isinstance(s, str) or not s:
        return {}
    parts = s.split("|")
    out: Dict[str, Any] = {}
    for idx, field in enumerate(_KERNEL_STRING_FIELDS):
        if idx >= len(parts):
            break
        val: Any = parts[idx]
        if field == "rate":
            m = re.fullmatch(r"rate([0-9.]+)", val)
            if m:
                try:
                    val = float(m.group(1))
                except ValueError:
                    pass
        elif field == "slot" and val.isdigit():
            val = int(val)
        out[field] = val
    for p in parts:
        m = re.fullmatch(r"land(\d+)/([0-9.]+)", p)
        if m:
            out["baselines.land_capture_tick"] = int(m.group(1))
            out["baselines.land_score"] = float(m.group(2))
        m = re.fullmatch(r"sea(\d+)/([0-9.]+)", p)
        if m:
            out["baselines.sea_capture_tick"] = int(m.group(1))
            out["baselines.sea_score"] = float(m.group(2))
    return out


def _canon_get(canon: Dict[str, Any], field: str) -> Any:
    cur: Any = canon
    for part in field.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return _MISSING
        cur = cur[part]
    return cur


def _drift(surface: str, field: str, canonical: Any, observed: Any, reason: str = "mismatch") -> Dict[str, Any]:
    return {
        "surface": surface,
        "field": field,
        "canonical": None if canonical is _MISSING else canonical,
        "observed": None if observed is _MISSING else observed,
        "reason": reason,
    }


def compare_kernel(canon: Dict[str, Any], kern: Dict[str, Any]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    observed: Dict[str, Any] = {}
    drift: List[Dict[str, Any]] = []
    for field in _KERNEL_DICT_FIELDS:
        if field in kern:
            observed[field] = kern[field]
    kstr = kern.get("kernel_identity")
    parsed = _parse_kernel_string(kstr)
    for field, val in parsed.items():
        # The in-kernel C string wins for the fields it carries.
        observed[field] = val
    for field, val in observed.items():
        c = _canon_get(canon, field)
        if c is _MISSING:
            continue
        if c != val or type(c) is not type(val) and not (isinstance(c, (int, float)) and isinstance(val, (int, float))):
            drift.append(_drift("kernel", field, c, val))
        elif isinstance(c, bool) != isinstance(val, bool):
            # bool is a subclass of int: False == 0 / True == 1 must still be drift.
            drift.append(_drift("kernel", field, c, val, "type_mismatch_bool_int"))
    if kern.get("registry_ok") is False:
        drift.append(_drift("kernel", "registry_ok", True, False, "kernel_bridge registry checks failed"))
    if kstr and kern.get("checks", {}).get("kernel_string") is False:
        drift.append(_drift("kernel", "kernel_identity", kern.get("_identity_expected"), kstr,
                            "ls_kernel_identity() differs from kernel_bridge IDENTITY_EXPECTED"))
    return observed, drift


# ---------------------------------------------------------------- desktop

def _extract_object_literal(text: str, start: int) -> Optional[str]:
    """Return the balanced {...} literal beginning at/after start (string-aware)."""
    i = text.find("{", start)
    if i < 0:
        return None
    depth = 0
    quote: Optional[str] = None
    j = i
    while j < len(text):
        ch = text[j]
        if quote:
            if ch == "\\":
                j += 2
                continue
            if ch == quote:
                quote = None
        elif ch in ("'", '"', "`"):
            quote = ch
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[i:j + 1]
        j += 1
    return None


def _js_object_to_dict(lit: str) -> Optional[Dict[str, Any]]:
    s = lit
    # Quote bare identifier keys.
    s = re.sub(r"([{,]\s*)([A-Za-z_$][\w$]*)\s*:", r'\1"\2":', s)
    # Single-quoted strings -> JSON strings.
    s = re.sub(r"'((?:[^'\\]|\\.)*)'", lambda m: json.dumps(m.group(1).replace('\\"', '"')), s)
    # Trailing commas.
    s = re.sub(r",\s*([}\]])", r"\1", s)
    try:
        val = json.loads(s)
    except ValueError:
        return None
    return val if isinstance(val, dict) else None


def _bool_values(text: str, pattern: str) -> List[bool]:
    return [m.group(1).lower() == "true" for m in re.finditer(pattern, text)]


_SCRIPT_BLOCK_RE = re.compile(r"<script\b[^>]*>.*?</script\s*>", re.IGNORECASE | re.DOTALL)


def _html_outside_scripts(text: str) -> str:
    """Return HTML with <script>...</script> blocks blanked (read-only view).

    Label text such as "slot26 PRESENT" is only meaningful in rendered markup;
    the same words inside JavaScript source must not count as a desktop mirror.
    """
    return _SCRIPT_BLOCK_RE.sub(" ", text)


def parse_desktop_mirror(path: Path) -> Dict[str, Any]:
    """Read ui/desktop.html from disk and extract the identity fields it mirrors."""
    info: Dict[str, Any] = {
        "path": "ui/desktop.html" if path == DESKTOP_HTML_PATH else str(path),
        "present": path.is_file(),
        "sha256": _file_sha256(path),
        "constant": None,
        "source": None,
        "fields": {},
        "parse_ok": False,
    }
    if not path.is_file():
        info["source"] = "missing"
        return info
    text = path.read_text(encoding="utf-8", errors="replace")

    for name in DESKTOP_CONSTANTS:
        m = re.search(r"\b" + name + r"\s*=\s*", text)
        if not m:
            continue
        lit = _extract_object_literal(text, m.end())
        obj = _js_object_to_dict(lit) if lit else None
        info["constant"] = name
        info["source"] = "desktop_constant:" + name
        if obj is None:
            info["parse_ok"] = False
            info["error"] = "constant_object_unparseable"
            return info
        info["fields"] = obj
        info["parse_ok"] = True
        return info

    # No named constant on current main: read the Sea identity fields the
    # desktop mirrors in its offline snapshots and labels.
    fields: Dict[str, Any] = {}
    occurrences: Dict[str, List[bool]] = {}
    reg = _bool_values(text, r"\bregistry_slot\s*[:=]\s*(true|false)\b")
    reg += _bool_values(text, r"\bsea_registry_slot\s*=\s*(true|false)\b")
    if reg:
        occurrences["registry_slot"] = reg
        fields["registry_slot"] = any(reg)
    ssp = _bool_values(text, r"\bsea_slot_present\s*[:=]\s*(true|false)\b")
    if ssp:
        occurrences["sea_slot_present"] = ssp
        fields["in_25_repo_registry"] = any(ssp)
    s26 = _bool_values(text, r"\bslot26_present\s*[:=]\s*(true|false)\b")
    if re.search(r"slot26\s+PRESENT", text):
        s26.append(True)
        if not re.search(r"slot26\s+PRESENT", _html_outside_scripts(text)):
            # The only "slot26 PRESENT" text is inside <script> source; not a mirror.
            s26.pop()
    if re.search(r"slot26\s+not added", text):
        s26.append(False)
    if s26:
        occurrences["slot26_present"] = s26
        fields["slot"] = 26 if any(s26) else "no-slot"
    counts = [int(x) for x in re.findall(r"\bpin_registry\s*:\s*\{\s*(?:total_)?modules\s*:\s*(\d+)", text)]
    counts += [int(x) for x in re.findall(r"\btotal_modules\s*:\s*(\d+)", text)]
    if counts:
        fields["pin_registry_modules"] = counts[0] if len(set(counts)) == 1 else counts
    info["source"] = "desktop_mirrored_fields"
    info["fields"] = fields
    info["occurrences"] = {k: {"count": len(v), "values": sorted(set(v))} for k, v in occurrences.items()}
    info["parse_ok"] = bool(fields)
    return info


def compare_desktop(canon: Dict[str, Any], mirror_fields: Dict[str, Any], desktop_mirror_keys: Dict[str, Any],
                    constant: Optional[str], pin_modules: Optional[int]) -> List[Dict[str, Any]]:
    drift: List[Dict[str, Any]] = []
    if constant:
        keys = list(desktop_mirror_keys.keys()) or list(mirror_fields.keys())
        for field in keys:
            c = _canon_get(canon, field)
            if field not in mirror_fields:
                drift.append(_drift("desktop", field, c, _MISSING, "missing_in_desktop_mirror"))
            elif mirror_fields[field] != c:
                drift.append(_drift("desktop", field, c, mirror_fields[field]))
        for field, val in mirror_fields.items():
            if field in keys:
                continue
            c = _canon_get(canon, field)
            if c is not _MISSING and c != val:
                drift.append(_drift("desktop", field, c, val))
        if constant == "SLOT26_IDENTITY":
            # A slot-26 constant is itself drift against the no-slot canonical identity.
            if not any(d["field"] == "slot" for d in drift):
                drift.append(_drift("desktop", "slot", canon.get("slot"), mirror_fields.get("slot", 26),
                                    "desktop mirrors SLOT26_IDENTITY"))
        return drift

    for field in ("registry_slot", "in_25_repo_registry", "slot"):
        c = _canon_get(canon, field)
        if field not in mirror_fields:
            drift.append(_drift("desktop", field, c, _MISSING, "not_mirrored_in_desktop"))
        elif mirror_fields[field] != c:
            drift.append(_drift("desktop", field, c, mirror_fields[field]))
    if "pin_registry_modules" in mirror_fields and pin_modules is not None:
        # Untouched ui/desktop.html offline static snapshot may still hold the 25-module core count;
        # live 28-module registry (with slots 26-28 JuniorLand/JuniorSea/goldend) is served via API.
        allowed_counts = {pin_modules, 25} if pin_modules == 28 else {pin_modules}
        if mirror_fields["pin_registry_modules"] not in allowed_counts:
            drift.append(_drift("desktop", "pin_registry_modules", pin_modules, mirror_fields["pin_registry_modules"]))
    return drift


def pin_registry_state() -> Dict[str, Any]:
    try:
        data = tomllib.loads(PIN_REGISTRY_PATH.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"ok": False, "modules": None, "sea_slot_present": None, "error": type(exc).__name__}
    mods = [m for m in data.get("modules", []) if isinstance(m, dict)]
    slots = sorted(m["slot"] for m in mods if isinstance(m.get("slot"), int))
    slot_map = {m["slot"]: str(m.get("slug", "")) for m in mods if isinstance(m.get("slot"), int)}
    sea = [m.get("slug") for m in mods if "sea" in str(m.get("slug", "")).lower()]
    triad_ok = (
        slot_map.get(26) == "JuniorLand"
        and slot_map.get(27) == "JuniorSea"
        and slot_map.get(28) == "goldend"
    )
    return {
        "modules": len(mods),
        "expected_modules": 28,
        "slots": [slots[0], slots[-1]] if slots else [],
        "sea_slot_present": bool(sea),
        "sea_slugs": sea,
        "slot26_present": 26 in slots,
        "slot27_present": 27 in slots,
        "slot28_present": 28 in slots,
        "pinned_triad_slots": {
            "JuniorLand": 26 if slot_map.get(26) == "JuniorLand" else None,
            "JuniorSea": 27 if slot_map.get(27) == "JuniorSea" else None,
            "goldend": 28 if slot_map.get(28) == "goldend" else None,
        },
        "ok": len(mods) == 28 and slot_map.get(5) == "JuniorMemSys" and slot_map.get(25) == "JuniorSolana" and triad_ok,
    }


def build_identity_binding(
    desktop_html_path: Optional[Any] = None,
    kernel_identity_fn: Optional[Callable[[], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Bind canonical, kernel and desktop identity surfaces. Read-only; never repairs."""
    desktop_path = Path(desktop_html_path) if desktop_html_path is not None else DESKTOP_HTML_PATH
    watched = [IDENTITY_PATH, LANDSEA_DIR / "registry_entry.json", KERNEL_BRIDGE_PATH,
               KERNEL_SO_PATH, desktop_path, DESKTOP_HTML_PATH, PIN_REGISTRY_PATH]
    before = {str(p): _file_sha256(p) for p in watched}

    errors: List[str] = []
    canon: Dict[str, Any] = {}
    mirror_keys: Dict[str, Any] = {}
    seal16 = ""
    try:
        canon, mirror_keys, ident_mod = load_canonical()
        seal16 = ident_mod.seal_of(canon)
    except Exception as exc:
        errors.append(f"canonical_unavailable:{type(exc).__name__}")

    kern: Dict[str, Any] = {}
    try:
        kern = dict((kernel_identity_fn or kernel_handshake)())
    except Exception as exc:
        errors.append(f"kernel_handshake_unavailable:{type(exc).__name__}")

    pin = pin_registry_state()
    desk = parse_desktop_mirror(desktop_path)

    kernel_observed, kernel_drift = compare_kernel(canon, kern) if canon and kern else ({}, [])
    if canon and not kern:
        kernel_drift = [_drift("kernel", "*", canon.get("name"), _MISSING, "kernel_handshake_unavailable")]
    desktop_drift = compare_desktop(canon, desk["fields"], mirror_keys, desk["constant"], pin.get("modules")) if canon else []
    if canon and not desk["present"]:
        desktop_drift = [_drift("desktop", "*", None, _MISSING, "desktop_html_missing")]
    elif canon and desk["present"] and not desk["parse_ok"]:
        desktop_drift = [_drift("desktop", "*", None, _MISSING, desk.get("error", "desktop_mirror_unparsed"))]

    drift_fields = kernel_drift + desktop_drift
    drift_detected = bool(drift_fields) or bool(errors)
    seal = sha256_seal(canon) if canon else ""

    after = {str(p): _file_sha256(p) for p in watched}
    unchanged = before == after

    return {
        "ok": not drift_detected and pin.get("ok") is True and unchanged,
        "route": "/api/identity/status",
        "read_only": True,
        "status": "drift_detected" if drift_detected else "no_drift",
        "drift_detected": drift_detected,
        "auto_repair": False,
        "repaired": False,
        "protocol": PROTOCOL,
        "rate": RATE,
        "bind": BIND,
        "model_pull": False,
        "daemon_started": False,
        "watts_measured": False,
        "m4_claimed": False,
        "home_is_linux_kernel_tree": False,
        "land_is_c_kernel": False,
        "sea_is_c_kernel": False,
        "c_kernel_owner": "goldend",
        "registry_slot": bool(canon.get("registry_slot", False)) if canon else False,
        "sea_role": "kernel filter surface and registry expansion candidate",
        "pin_registry": pin,
        "sha256_seal": seal,
        "sha256_seal_bits": 256,
        "identity_seal_16": seal16,
        "seal_input": "sha256(json.dumps(canonical, sort_keys=True, separators=(',', ':')).encode('utf-8'))",
        "canonical": {
            "source": "bench/landsea/identity.py canonical() <- bench/landsea/registry_entry.json",
            "dynamic_import": bool(canon),
            "fields": canon,
        },
        "kernel": {
            "source": "bench/landsea/kernel_bridge.py identity() / ls_kernel_identity()",
            "engine": kern.get("engine"),
            "kernel_identity": kern.get("kernel_identity"),
            "kernel_verified": kern.get("kernel_verified"),
            "registry_ok": kern.get("registry_ok"),
            "observed": kernel_observed,
            "drift": kernel_drift,
        },
        "desktop": {
            "source": desk["source"],
            "constant": desk["constant"],
            "named_constant_present": desk["constant"] is not None,
            "path": desk["path"],
            "html_sha256": desk["sha256"],
            "observed": desk["fields"],
            "occurrences": desk.get("occurrences"),
            "drift": desktop_drift,
        },
        "drift_fields": drift_fields,
        "surfaces_unchanged_during_check": unchanged,
        "errors": errors,
        "note": (
            "Identity surfaces bound: canonical registry_entry, kernel handshake, desktop mirror. "
            + ("No drift." if not drift_detected else "Drift reported per field; nothing repaired.")
            + " Registry pins 28 modules (slots 26-28: JuniorLand, JuniorSea, goldend); JuniorLandSea stays probe-only."
        ),
    }


def identity_binding_summary(binding: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Compact reference for nesting on GET /api/protocol/status."""
    b = binding if binding is not None else build_identity_binding()
    return {
        "route": "/api/identity/status",
        "status": b["status"],
        "drift_detected": b["drift_detected"],
        "sha256_seal": b["sha256_seal"],
        "identity_seal_16": b["identity_seal_16"],
        "kernel_drift_count": len(b["kernel"]["drift"]),
        "desktop_drift_count": len(b["desktop"]["drift"]),
        "desktop_source": b["desktop"]["source"],
        "auto_repair": False,
        "repaired": False,
        "registry_slot": b["registry_slot"],
    }


if __name__ == "__main__":
    print(json.dumps(build_identity_binding(), indent=1, sort_keys=True))
