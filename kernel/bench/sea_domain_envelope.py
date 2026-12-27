#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Protocol: goldend-osai-omega/1
"""Sea domain envelope wiring for JuniorHome. Not a registry slot.

Wires JuniorSea's landed src/juniorsea/domain_envelope.py (65c87eb) into
JuniorHome without inventing a pin. When a JuniorSea checkout is available
(--juniorsea-root, $JUNIORSEA_ROOT, or a juniorsea package on sys.path) the
placement, probe and tiny L0/L1 workload are delegated to that module and
checked for agreement with the local mirror. Otherwise the same contract is
mirrored standalone.

Sea has no slot in config/pin_registry.toml and must not get one; this module
reads that file (stdlib tomllib) and fails if a sea slot appears.
Home is not a Linux kernel tree. Sea is not a C kernel. Watts unmeasured.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import json
import os
import platform
import sys
import time
import tomllib
from pathlib import Path
from typing import Any

PROTOCOL = "goldend-osai-omega/1"
RATE = 0.05
BIND = "127.0.0.1"
SEA_REPO = "JuniorSea"
SEA_SOURCE = "src/juniorsea/domain_envelope.py"
SEA_COMMIT = "65c87eb"
LAND_PINS = ("JuniorOmega", "JuniorEngrTools", "JuniorClimbs", "JuniorDrive")
HOME_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REGISTRY = HOME_ROOT / "config" / "pin_registry.toml"

# Fields compared between the local mirror and the imported JuniorSea module.
AGREE_PLACE = ("domain", "registry_slot", "chosen", "default", "optional",
               "present", "c_kernel", "cpu_bound", "fallback_reason")
AGREE_EXEC = ("ok", "domain", "registry_slot", "default_layer", "optional_layers",
              "c_kernel", "c_kernel_owner", "cpu_bound", "protocol", "rate",
              "model_pull", "bind", "hid_on_equity", "watts_measured",
              "m4_claim_used", "boundary", "placed_layer", "layer_used",
              "fallback_reason", "parity_vs_l0", "state", "note", "close")


# --- mirror of juniorsea.domain_envelope (65c87eb) -------------------------

def probe() -> dict[str, bool]:
    have = {"L0": True, "L1": False}
    try:
        import numpy  # noqa: F401
        have["L1"] = True
    except Exception:
        have["L1"] = False
    return have


def place(force_l0: bool = False) -> dict[str, Any]:
    have = probe()
    chosen = "L1" if have["L1"] and not force_l0 else "L0"
    reason = "force_l0" if force_l0 else (None if chosen == "L1" else "l1_numpy_absent")
    return {"domain": "sea", "registry_slot": False, "chosen": chosen,
            "default": "L0", "optional": ["L1"], "present": have,
            "c_kernel": False, "cpu_bound": True, "fallback_reason": reason}


def _step_l0(n: int = 2000) -> tuple[float, float]:
    speed = y = vy = 0.0
    dt = 1.0 / 60.0
    for _ in range(n):
        speed += (4.0 - 0.35 * speed - 0.02 * speed * abs(speed)) * dt
        ay = -18.0 * y - 6.0 * vy
        vy += ay * dt
        y += vy * dt
    return round(speed, 6), round(y, 6)


def _step_l1(n: int = 2000) -> tuple[float, float]:
    import numpy as np
    speed = y = vy = 0.0
    dt = 1.0 / 60.0
    for _ in range(n):
        speed = float(speed + (4.0 - 0.35 * speed - 0.02 * speed * abs(speed)) * dt)
        ay = float(-18.0 * y - 6.0 * vy)
        vy = float(vy + ay * dt)
        y = float(y + vy * dt)
    return round(speed, 6), round(y, 6)


def execute(force_l0: bool = False) -> dict[str, Any]:
    placement = place(force_l0)
    t0 = time.perf_counter()
    l0 = _step_l0()
    l0_ms = (time.perf_counter() - t0) * 1000
    used, used_row, used_ms, reason = "L0", l0, l0_ms, placement["fallback_reason"]
    parity = {"checked": False, "exact": None}
    if placement["chosen"] == "L1":
        try:
            t1 = time.perf_counter()
            l1 = _step_l1()
            l1_ms = (time.perf_counter() - t1) * 1000
            exact = l1 == l0
            parity = {"checked": True, "exact": exact}
            if exact:
                used, used_row, used_ms, reason = "L1", l1, l1_ms, None
            else:
                reason = "l1_parity_mismatch"
        except Exception as exc:
            reason = f"l1_error:{type(exc).__name__}"
            parity = {"checked": True, "exact": False}
    digest = hashlib.sha256(json.dumps(used_row).encode()).hexdigest()[:16]
    note = f"sea domain envelope used={used} registry_slot=false"
    close = hashlib.sha256(f"{PROTOCOL}|{RATE}|{note}|{digest}".encode()).hexdigest()[:16]
    ledger_prev = "0" * 16
    ledger_close = hashlib.sha256((ledger_prev + digest + note).encode("utf-8")).hexdigest()[:16]
    return {
        "ok": True, "domain": "sea", "registry_slot": False,
        "default_layer": "L0", "optional_layers": ["L1"], "c_kernel": False,
        "c_kernel_owner": "goldend", "cpu_bound": True, "protocol": PROTOCOL,
        "rate": RATE, "model_pull": False, "bind": BIND, "hid_on_equity": False,
        "host_arch": platform.machine(), "watts_measured": False,
        "m4_claim_used": False, "boundary": "user-space",
        "placed_layer": placement["chosen"], "layer_used": used,
        "fallback_reason": reason, "parity_vs_l0": parity,
        "state": list(used_row), "l0_ms": round(l0_ms, 3),
        "used_ms": round(used_ms, 3), "note": note, "close": close,
        "ledger_prev": ledger_prev, "ledger_close": ledger_close,
    }


# --- JuniorSea discovery ---------------------------------------------------

def _envelope_file(root: Path) -> Path | None:
    for cand in (root / SEA_SOURCE, root / "juniorsea" / "domain_envelope.py",
                 root / "domain_envelope.py" if root.name == "juniorsea" else None):
        if cand is not None and cand.is_file():
            return cand
    return None


def find_juniorsea(juniorsea_root: str | os.PathLike[str] | None = None) -> tuple[Path | None, str | None]:
    """Return (path to domain_envelope.py, how it was found) or (None, None)."""
    if juniorsea_root:
        f = _envelope_file(Path(juniorsea_root).expanduser().resolve())
        return (f, "--juniorsea-root") if f else (None, "--juniorsea-root:not_found")
    env = os.environ.get("JUNIORSEA_ROOT")
    if env:
        f = _envelope_file(Path(env).expanduser().resolve())
        return (f, "JUNIORSEA_ROOT") if f else (None, "JUNIORSEA_ROOT:not_found")
    for entry in sys.path:
        if not entry:
            continue
        try:
            f = _envelope_file(Path(entry).resolve())
        except OSError:
            continue
        if f is not None:
            return f, "sys.path"
    return None, None


def load_juniorsea(path: Path) -> Any:
    """Load domain_envelope.py by file path, without running juniorsea/__init__.py."""
    name = "_juniorhome_linked_juniorsea_domain_envelope"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for fn in ("probe", "place", "execute"):
        if not callable(getattr(mod, fn, None)):
            raise ImportError(f"{path} lacks {fn}()")
    return mod


# --- registry check --------------------------------------------------------

def _is_sea_name(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    v = value.strip().lower().replace("_", "").replace("-", "").replace(" ", "")
    return v in {"sea", "juniorsea", "seadomain", "domainsea"} or v.startswith("juniorsea")


def _walk(node: Any, path: str, hits: list[str]) -> None:
    if isinstance(node, dict):
        for k, v in node.items():
            here = f"{path}.{k}" if path else str(k)
            if _is_sea_name(k):
                hits.append(f"{here} (key)")
            _walk(v, here, hits)
    elif isinstance(node, list):
        for i, v in enumerate(node):
            _walk(v, f"{path}[{i}]", hits)
    elif _is_sea_name(node) and not path.startswith("protocol.federation_triad"):
        # protocol.federation_triad names JuniorSea as a federation member, not a slot.
        hits.append(f"{path}={node!r}")


def check_registry(registry: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    path = Path(registry) if registry else DEFAULT_REGISTRY
    out: dict[str, Any] = {"path": str(path), "exists": path.is_file()}
    if not path.is_file():
        out.update({"ok": False, "sea_slot_present": None, "sea_hits": [],
                    "error": "pin_registry.toml not found"})
        return out
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        out.update({"ok": False, "sea_slot_present": None, "sea_hits": [],
                    "error": f"parse_error:{type(exc).__name__}"})
        return out
    hits: list[str] = []
    _walk(data, "", hits)
    modules = data.get("modules", [])
    slugs = [m.get("slug") for m in modules if isinstance(m, dict)]
    land = [s for s in LAND_PINS if s in slugs]
    proto = data.get("protocol", {}) if isinstance(data.get("protocol"), dict) else {}
    out.update({
        "ok": not hits,
        "sea_slot_present": bool(hits),
        "sea_hits": hits,
        "module_count": len(slugs),
        "registry_slugs": slugs,
        "land_pins_found": land,
        "land_pins_expected": list(LAND_PINS),
        "federation_triad": proto.get("federation_triad"),
        "registry_protocol": proto.get("id"),
        "registry_rate": proto.get("rate"),
        "registry_model_pull": proto.get("model_pull"),
        "registry_bind_host": proto.get("bind_host"),
    })
    return out


# --- report ----------------------------------------------------------------

def envelope_report(force_l0: bool = False,
                    juniorsea_root: str | os.PathLike[str] | None = None,
                    registry: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    mirror_place = place(force_l0)
    mirror_exec = execute(force_l0)
    src, how = find_juniorsea(juniorsea_root)
    link: dict[str, Any] = {"requested": bool(juniorsea_root), "found_via": how,
                            "source": str(src) if src else None}
    source_mode = "mirrored_standalone"
    placement, run = mirror_place, mirror_exec
    errors: list[str] = []
    if src is not None:
        try:
            js = load_juniorsea(src)
            placement = js.place(force_l0)
            run = js.execute(force_l0)
            js_probe = js.probe()
            diffs = [f"place.{k}" for k in AGREE_PLACE if placement.get(k) != mirror_place.get(k)]
            diffs += [f"execute.{k}" for k in AGREE_EXEC if run.get(k) != mirror_exec.get(k)]
            if js_probe != probe():
                diffs.append("probe")
            link.update({"agree": not diffs, "differences": diffs,
                         "juniorsea_probe": js_probe,
                         "juniorsea_close": run.get("close")})
            source_mode = "imported_juniorsea"
            if diffs:
                errors.append("juniorsea_disagreement")
        except Exception as exc:
            link.update({"agree": False, "error": f"{type(exc).__name__}: {exc}"})
            errors.append("juniorsea_load_error")
            placement, run = mirror_place, mirror_exec
    elif how and how.endswith(":not_found"):
        link["agree"] = False
        errors.append("juniorsea_root_not_found")
    else:
        link["agree"] = None

    reg = check_registry(registry)
    if not reg["ok"]:
        errors.append("sea_slot_in_pin_registry" if reg.get("sea_slot_present") else "pin_registry_unreadable")

    invariants_ok = (
        run.get("domain") == "sea" and run.get("registry_slot") is False
        and run.get("c_kernel") is False and run.get("protocol") == PROTOCOL
        and run.get("rate") == RATE and run.get("model_pull") is False
        and run.get("bind") == BIND and run.get("hid_on_equity") is False
        and placement.get("registry_slot") is False
    )
    if not invariants_ok:
        errors.append("envelope_invariant_violation")
    if force_l0 and run.get("layer_used") != "L0":
        errors.append("force_l0_not_honored")

    return {
        "ok": not errors,
        "errors": errors,
        "repo": "JuniorHome",
        "wires": SEA_REPO,
        "wires_source": SEA_SOURCE,
        "wires_commit": SEA_COMMIT,
        "source_mode": source_mode,
        "juniorsea_link": link,
        "domain": "sea",
        "registry_slot": False,
        "default_layer": "L0",
        "optional_layers": ["L1"],
        "c_kernel": False,
        "c_kernel_owner": "goldend",
        "cpu_bound": True,
        "protocol": PROTOCOL,
        "rate": RATE,
        "model_pull": False,
        "bind": BIND,
        "hid_on_equity": False,
        "home_is_linux_kernel_tree": False,
        "watts_measured": False,
        "m4_claim_used": False,
        "boundary": "user-space",
        "host_arch": platform.machine(),
        "placement": placement,
        "placed_layer": run.get("placed_layer"),
        "layer_used": run.get("layer_used"),
        "fallback_reason": run.get("fallback_reason"),
        "parity_vs_l0": run.get("parity_vs_l0"),
        "state": run.get("state"),
        "l0_ms": run.get("l0_ms"),
        "used_ms": run.get("used_ms"),
        "sea_close": run.get("close"),
        "mirror_close": mirror_exec.get("close"),
        "pin_registry": reg,
    }


def selftest(force_l0: bool = False,
             juniorsea_root: str | os.PathLike[str] | None = None,
             registry: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    row = envelope_report(force_l0, juniorsea_root, registry)
    checks = {
        "report_ok": row["ok"],
        "domain_sea": row["domain"] == "sea",
        "registry_slot_false": row["registry_slot"] is False,
        "no_sea_slot_in_pin_registry": row["pin_registry"].get("sea_slot_present") is False,
        "land_pins_present": row["pin_registry"].get("land_pins_found") == list(LAND_PINS),
        "c_kernel_false": row["c_kernel"] is False,
        "home_not_linux_kernel_tree": row["home_is_linux_kernel_tree"] is False,
        "force_l0_uses_l0": (not force_l0) or row["layer_used"] == "L0",
        "l1_parity_exact_when_used": row["layer_used"] != "L1" or row["parity_vs_l0"] == {"checked": True, "exact": True},
    }
    if row["source_mode"] == "imported_juniorsea":
        checks["juniorsea_agrees"] = row["juniorsea_link"].get("agree") is True
    if juniorsea_root:
        checks["juniorsea_imported"] = row["source_mode"] == "imported_juniorsea"
    ok = all(checks.values())
    return {
        "ok": ok, "selftest": "PASS" if ok else "FAIL", "checks": checks,
        "errors": row["errors"], "source_mode": row["source_mode"],
        "placed_layer": row["placed_layer"], "layer_used": row["layer_used"],
        "fallback_reason": row["fallback_reason"], "parity_vs_l0": row["parity_vs_l0"],
        "sea_close": row["sea_close"], "host_arch": row["host_arch"],
        "registry_slot": False,
        "sea_slot_present": row["pin_registry"].get("sea_slot_present"),
        "land_pins_found": row["pin_registry"].get("land_pins_found"),
        "report": row,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selftest", action="store_true", help="run selftest checks")
    ap.add_argument("--json", action="store_true", help="print full JSON")
    ap.add_argument("--force-l0", action="store_true", help="stay on the L0 default")
    ap.add_argument("--juniorsea-root", default=None, help="JuniorSea checkout (or its src dir)")
    ap.add_argument("--pin-registry", default=None, help="override config/pin_registry.toml path")
    a = ap.parse_args(argv)
    if a.selftest:
        res = selftest(a.force_l0, a.juniorsea_root, a.pin_registry)
    else:
        res = envelope_report(a.force_l0, a.juniorsea_root, a.pin_registry)
    if a.json:
        print(json.dumps(res, indent=2))
    elif a.selftest:
        print(f"sea_domain_envelope selftest: {res['selftest']} source_mode={res['source_mode']} "
              f"placed={res['placed_layer']} used={res['layer_used']} "
              f"sea_slot_present={res['sea_slot_present']} close={res['sea_close']}")
    else:
        print(f"sea_domain_envelope ok={res['ok']} source_mode={res['source_mode']} "
              f"domain={res['domain']} registry_slot={res['registry_slot']} "
              f"placed={res['placed_layer']} used={res['layer_used']} close={res['sea_close']}")
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
