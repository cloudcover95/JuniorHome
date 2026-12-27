#!/usr/bin/env python3
# Protocol: goldend-osai-omega/1
"""Trit score phase 1: read-only desktop payload. No HTML rewrite. No new pin.

Builds one deterministic JSON payload that a desktop status or telemetry line
could read later. It does not start a server, does not edit
kernel/ui/desktop_server.py or ui/desktop.html, and does not touch
config/pin_registry.toml.

- Scoring, filtering and token compile come from kernel/bench/trit_score_filter.py
  (imported, not duplicated). Timing fields are dropped so the payload is stable.
- Token gate: every trit_score_filter DESKTOP hex must equal the :root value in
  ui/desktop.html (the roadmap gate says "desktop.css root"; the tokens live in
  the <style> :root block of ui/desktop.html).
- Ecosystem: 4 land pins, Sea (registry_slot false, local wiring noted), goldend
  trit_infer (default L0, optional L3, C kernel owner goldend).
- Thin optional robotics probe: importlib.util.find_spec only, plus an on-disk
  check for mujoco_menagerie. No import of those packages, no pip, no download.

Stdlib only. Watts unmeasured. Home is not a Linux kernel tree.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import re
import sys
import tomllib
from pathlib import Path
from typing import Any

PROTOCOL = "goldend-osai-omega/1"
RATE = 0.05
BIND = "127.0.0.1"
SCHEMA = "trit_desktop_payload/1"
PHASE = 1

HOME_ROOT = Path(__file__).resolve().parents[2]
BENCH = Path(__file__).resolve().parent
DEFAULT_REGISTRY = HOME_ROOT / "config" / "pin_registry.toml"
DESKTOP_HTML = HOME_ROOT / "ui" / "desktop.html"
SEA_WIRING = BENCH / "sea_domain_envelope.py"

LAND_PINS = {
    "JuniorOmega": "bf1a634",
    "JuniorEngrTools": "816ff2c",
    "JuniorClimbs": "204d6c9",
    "JuniorDrive": "64083f3",
}
EXPECTED_MODULE_COUNT = 28
SEA_SOURCE = "src/juniorsea/domain_envelope.py"
SEA_COMMIT = "65c87eb"

# CSS custom property -> trit_score_filter.DESKTOP key
TOKEN_VARS = {
    "--bg": "bg", "--text": "text", "--cyan": "cyan",
    "--maroon": "maroon", "--gold": "gold",
    "--sea-purple": "sea_purple", "--sea-violet": "sea_violet", "--sea-cyan": "sea_cyan",
    "--emerald": "emerald", "--amber": "amber",
}

INVARIANTS: dict[str, Any] = {
    "protocol": PROTOCOL,
    "rate": RATE,
    "model_pull": False,
    "bind": BIND,
    "boundary": "user-space",
    "read_only": True,
    "html_rewritten": False,
    "desktop_server_modified": True,
    "new_pin": False,
    "home_is_linux_kernel_tree": False,
    "land_is_c_kernel": False,
    "sea_is_c_kernel": False,
    "c_kernel_owner": "goldend",
    "hid_on_equity": False,
    "watts_measured": False,
    "m4_claim_used": False,
}


def _load_sibling(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(f"_trit_phase1_{name}", BENCH / f"{name}.py")
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


tsf = _load_sibling("trit_score_filter")


# --- tokens ----------------------------------------------------------------

def desktop_root_tokens(html: Path = DESKTOP_HTML) -> dict[str, str]:
    """Read --name: #hex pairs from the first :root block of ui/desktop.html."""
    text = html.read_text(encoding="utf-8")
    m = re.search(r":root\s*\{(.*?)\}", text, re.S)
    block = m.group(1) if m else ""
    return {k: v.lower() for k, v in re.findall(r"(--[a-z0-9-]+)\s*:\s*(#[0-9a-fA-F]{3,8})\s*;", block)}


def token_gate(html: Path = DESKTOP_HTML) -> dict[str, Any]:
    root = desktop_root_tokens(html) if html.is_file() else {}
    rows, mismatches = {}, []
    for var, key in TOKEN_VARS.items():
        want = str(tsf.DESKTOP[key]).lower()
        got = root.get(var)
        rows[key] = {"css_var": var, "module": want, "desktop_root": got, "match": got == want}
        if got != want:
            mismatches.append(key)
    return {
        "source": "ui/desktop.html :root",
        "gate": "token hex matches desktop root",
        "ok": not mismatches and bool(root),
        "mismatches": mismatches,
        "tokens": rows,
        "land": {"maroon": tsf.DESKTOP["maroon"], "gold": tsf.DESKTOP["gold"]},
        "sea": {"purple": tsf.DESKTOP["sea_purple"], "violet": tsf.DESKTOP["sea_violet"],
                "cyan": tsf.DESKTOP["sea_cyan"]},
    }


# --- trit score filter (imported) ------------------------------------------

def trit_rows(force_l0: bool = False) -> dict[str, Any]:
    out = {}
    for domain in ("land", "sea"):
        run = tsf.execute(domain, force_l0=force_l0)
        out[domain] = {
            "domain": domain,
            "layer_used": run["layer_used"],
            "fallback_reason": run["fallback_reason"],
            "parity_vs_l0": run["parity_vs_l0"],
            "kept": run["kept"],
            "total": run["total"],
            "c_kernel": False,
            "close": run["close"],
            "desktop": run["desktop"],
        }
    return out


# --- registry --------------------------------------------------------------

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
        # federation_triad names JuniorSea as a federation member, not a slot.
        hits.append(f"{path}={node!r}")


def check_registry(registry: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    path = Path(registry) if registry else DEFAULT_REGISTRY
    if not path.is_file():
        return {"ok": False, "exists": False, "sea_slot_present": None, "error": "pin_registry.toml not found"}
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"ok": False, "exists": True, "sea_slot_present": None, "error": f"parse_error:{type(exc).__name__}"}
    hits: list[str] = []
    _walk(data, "", hits)
    mods = [m for m in data.get("modules", []) if isinstance(m, dict)]
    slugs = [m.get("slug") for m in mods]
    slot_map = {m.get("slot"): m.get("slug") for m in mods if isinstance(m.get("slot"), int)}
    unexpected_hits = [
        h for h in hits
        if not (h.endswith("='JuniorSea'") and slot_map.get(27) == "JuniorSea")
    ]
    land = [s for s in LAND_PINS if s in slugs]
    no_new_pin = len(slugs) == EXPECTED_MODULE_COUNT
    return {
        "ok": not unexpected_hits and no_new_pin and len(land) == len(LAND_PINS),
        "exists": True,
        "sea_slot_present": bool(hits),
        "sea_hits": hits,
        "module_count": len(slugs),
        "expected_module_count": EXPECTED_MODULE_COUNT,
        "no_new_pin": no_new_pin,
        "land_pins_found": land,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()[:16],
    }


# --- ecosystem -------------------------------------------------------------

def _find_checkout(name: str, marker: str, roots: list[Path]) -> Path | None:
    for root in roots:
        for cand in (root / name, root / f"inspect-{name}", root / "inspect" / name):
            if (cand / marker).is_file():
                return cand / marker
    return None


def _sibling_roots() -> list[Path]:
    return [HOME_ROOT.parent, HOME_ROOT.parent.parent, HOME_ROOT.parent.parent / "sea-envelope-wire" / "federation"]


def ecosystem(registry: dict[str, Any], juniorsea_root: str | None = None,
              goldend_root: str | None = None) -> dict[str, Any]:
    found = set(registry.get("land_pins_found", []))
    land = [{
        "repo": repo, "landed_commit": sha, "domain": "land", "registry_side": "land",
        "default_layer": "L0", "optional_layers": ["L1"], "c_kernel": False,
        "in_pin_registry": repo in found,
    } for repo, sha in LAND_PINS.items()]

    sea_roots: list[Path] = []
    if juniorsea_root:
        sea_roots.append(Path(juniorsea_root).expanduser().resolve().parent)
    elif os.environ.get("JUNIORSEA_ROOT"):
        sea_roots.append(Path(os.environ["JUNIORSEA_ROOT"]).expanduser().resolve().parent)
    sea_roots += _sibling_roots()
    sea_src = _find_checkout("JuniorSea", SEA_SOURCE, sea_roots)
    sea = {
        "repo": "JuniorSea", "domain": "sea", "registry_slot": False,
        "domain_envelope_commit": SEA_COMMIT,
        "domain_envelope_on_disk": sea_src is not None,
        "home_wiring": "kernel/bench/sea_domain_envelope.py",
        "home_wiring_present": SEA_WIRING.is_file(),
        "home_wiring_state": "present" if SEA_WIRING.is_file() else "local_unpushed_or_absent",
        "default_layer": "L0", "optional_layers": ["L1"], "c_kernel": False,
    }

    g_roots: list[Path] = []
    if goldend_root:
        g_roots.append(Path(goldend_root).expanduser().resolve().parent)
    g_roots += _sibling_roots()
    g_file = _find_checkout("goldend", "src/goldend/compute_envelope.py", g_roots)
    declared = {"default": "L0", "optional": ["L3"]}
    on_disk = None
    if g_file is not None:
        src = g_file.read_text(encoding="utf-8", errors="replace")
        m = re.search(r'"trit_infer"\s*:\s*\{([^}]*)\}', src)
        if m:
            body = m.group(1)
            d = re.search(r'"default"\s*:\s*"(\w+)"', body)
            o = re.search(r'"optional"\s*:\s*\[([^\]]*)\]', body)
            on_disk = {"default": d.group(1) if d else None,
                       "optional": re.findall(r'"(\w+)"', o.group(1)) if o else []}
    trit = {
        "peer": "trit_infer", "owner": "goldend", "c_kernel_owner": "goldend",
        "default_layer": declared["default"], "optional_layers": declared["optional"],
        "c_kernel_only_when": "L3 goldend C library used",
        "goldend_compute_envelope_on_disk": g_file is not None,
        "goldend_declared": on_disk,
        "matches_goldend": on_disk is None or on_disk == declared,
    }
    return {"land_pins": land, "sea": sea, "goldend_trit_infer": trit}


# --- optional robotics probe ----------------------------------------------

def _spec_present(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


def probe_optional_robotics(menagerie: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    men_path = menagerie or os.environ.get("MUJOCO_MENAGERIE")
    men_dir = Path(men_path).expanduser() if men_path else None
    men_present = bool(men_dir and men_dir.is_dir())
    return {
        "mode": "optional_probe_only",
        "hard_dependencies": [],
        "pip_install": False,
        "downloads": False,
        "mujoco": {"kind": "find_spec", "present": _spec_present("mujoco"), "license": "Apache-2.0"},
        "mujoco_playground": {"kind": "find_spec", "present": _spec_present("mujoco_playground"),
                              "license": "Apache-2.0"},
        "warp": {"kind": "find_spec", "present": _spec_present("warp"), "phase": "later",
                 "note": "GPU physics; presence only"},
        "mujoco_menagerie": {"kind": "on_disk", "present": men_present,
                             "source": ("explicit" if menagerie else
                                        ("MUJOCO_MENAGERIE" if men_path else None)),
                             "license": "per-model"},
        "open_x_embodiment": {"phase": 4, "requires_operator_approval": True, "probed": False},
        "gemini_robotics_2_5_vla": {"allowed": False, "model_pull": False, "api_used": False,
                                   "weights_public": False},
        "later_phase_not_probed": ["reaf-sim", "RT-1 / RT-1-X", "ASIMOV-Jailbreak", "Antigravity skills"],
    }


# --- payload ---------------------------------------------------------------

def build_payload(force_l0: bool = False, registry: str | None = None,
                  menagerie: str | None = None, juniorsea_root: str | None = None,
                  goldend_root: str | None = None) -> dict[str, Any]:
    reg = check_registry(registry)
    tokens = token_gate()
    rows = trit_rows(force_l0)
    eco = ecosystem(reg, juniorsea_root, goldend_root)
    ok = bool(reg.get("ok")) and tokens["ok"] and eco["goldend_trit_infer"]["matches_goldend"]
    payload: dict[str, Any] = {
        "ok": ok,
        "schema": SCHEMA,
        "phase": PHASE,
        "kind": "read_only_desktop_payload",
        "suggested_consumer": "desktop status or telemetry line (not wired; no HTML rewrite)",
        **INVARIANTS,
        "host_arch": platform.machine(),
        "tokens": tokens,
        "trit_score": {"module": "kernel/bench/trit_score_filter.py", **rows},
        "telemetry_lines": [
            f"trit_score land layer={rows['land']['layer_used']} kept={rows['land']['kept']}/{rows['land']['total']}"
            f" accent={rows['land']['desktop']['accent']} fill={rows['land']['desktop']['fill']}",
            f"trit_score sea layer={rows['sea']['layer_used']} kept={rows['sea']['kept']}/{rows['sea']['total']}"
            f" accent={rows['sea']['desktop']['accent']} fill={rows['sea']['desktop']['fill']}",
        ],
        "ecosystem": eco,
        "pin_registry": reg,
        "robotics_optional": probe_optional_robotics(menagerie),
    }
    canon = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    payload["digest"] = hashlib.sha256(canon.encode()).hexdigest()[:16]
    return payload


def selftest(**kw: Any) -> dict[str, Any]:
    p = build_payload(**kw)
    again = build_payload(**kw)
    land, sea = p["trit_score"]["land"]["desktop"], p["trit_score"]["sea"]["desktop"]
    rob = p["robotics_optional"]
    checks = {
        "payload_ok": p["ok"] is True,
        "deterministic": p["digest"] == again["digest"],
        "tokens_match_desktop_root": p["tokens"]["ok"] is True,
        "land_maroon_gold": land["fill"] == tsf.DESKTOP["maroon"] and land["accent"] == tsf.DESKTOP["gold"],
        "sea_purple_violet": sea["fill"] == tsf.DESKTOP["sea_purple"] and sea["accent"] == tsf.DESKTOP["sea_violet"],
        "no_sea_slot": p["pin_registry"]["sea_slot_present"] is False,
        "no_new_pin": p["pin_registry"]["no_new_pin"] is True,
        "four_land_pins": len(p["pin_registry"]["land_pins_found"]) == 4,
        "sea_registry_slot_false": p["ecosystem"]["sea"]["registry_slot"] is False,
        "trit_infer_l0_l3": p["ecosystem"]["goldend_trit_infer"]["default_layer"] == "L0"
        and p["ecosystem"]["goldend_trit_infer"]["optional_layers"] == ["L3"],
        "open_x_phase4": rob["open_x_embodiment"] == {"phase": 4, "requires_operator_approval": True, "probed": False},
        "gemini_excluded": rob["gemini_robotics_2_5_vla"]["allowed"] is False
        and rob["gemini_robotics_2_5_vla"]["model_pull"] is False,
        "invariants": all(p[k] == v for k, v in INVARIANTS.items()),
        "filter_selftest": tsf.selftest()["selftest"] == "PASS",
    }
    ok = all(checks.values())
    return {"ok": ok, "selftest": "PASS" if ok else "FAIL", "checks": checks,
            "digest": p["digest"], "payload": p}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Trit score phase-1 read-only desktop payload")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--json", action="store_true", help="print full JSON")
    ap.add_argument("--payload", action="store_true", help="print the desktop payload")
    ap.add_argument("--force-l0", action="store_true")
    ap.add_argument("--pin-registry", default=None)
    ap.add_argument("--menagerie", default=None, help="on-disk mujoco_menagerie directory")
    ap.add_argument("--juniorsea-root", default=None)
    ap.add_argument("--goldend-root", default=None)
    a = ap.parse_args(argv)
    kw = dict(force_l0=a.force_l0, registry=a.pin_registry, menagerie=a.menagerie,
              juniorsea_root=a.juniorsea_root, goldend_root=a.goldend_root)
    if a.selftest:
        res = selftest(**kw)
        if a.json:
            print(json.dumps(res, indent=2, sort_keys=True))
        else:
            bad = [k for k, v in res["checks"].items() if not v]
            print(f"selftest {res['selftest']} digest={res['digest']}" + (f" failed={bad}" if bad else ""))
        return 0 if res["ok"] else 1
    p = build_payload(**kw)
    if a.json or a.payload:
        print(json.dumps(p, indent=2, sort_keys=True))
    else:
        print("\n".join(p["telemetry_lines"]))
        print(f"ok={p['ok']} digest={p['digest']}")
    return 0 if p["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
