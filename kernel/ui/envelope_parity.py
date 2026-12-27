#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Protocol: goldend-osai-omega/1
"""Read-only cross-repo envelope parity note: JuniorHome bench/landsea/envelope.py
vs goldend src/goldend/compute_envelope.py.

Status field only (surfaced as ``envelope_parity`` on GET /api/protocol/status).
- Home's envelope is loaded dynamically from bench/landsea/envelope.py (no static copy).
- goldend is located only if it is already importable, already checked out on disk
  (explicit ``goldend_path``, ``GOLDEND_REPO_PATH``, or a sibling checkout), or not at all.
  Never clones, never syncs, never copies goldend code into JuniorHome, never pulls models.
- goldend's compute_envelope.py is read with ``ast`` only (never executed, never imported).
- Shared declared fields are compared field by field; drift is reported, never repaired.
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
HOME_ENVELOPE_REL = "bench/landsea/envelope.py"
GOLDEND_ENVELOPE_REL = "src/goldend/compute_envelope.py"
GOLDEND_ENV_VAR = "GOLDEND_REPO_PATH"

RULES: Dict[str, Any] = {
    "protocol": "goldend-osai-omega/1",
    "rate": 0.05,
    "model_pull": False,
    "bind": "127.0.0.1",
    "watts_measured": False,
    "m4_claimed": False,
    "home_is_linux_kernel_tree": False,
    "land_is_c_kernel": False,
    "sea_is_c_kernel": False,
    "c_kernel_owner": "goldend",
    "read_only": True,
    "sync_performed": False,
    "auto_repair": False,
    "repaired": False,
    "cloned": False,
    "clone_attempted": False,
    "goldend_code_copied": False,
    "goldend_executed": False,
}


def _sha(path: Path) -> Optional[str]:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def _load_home_envelope() -> Tuple[Optional[Any], Dict[str, Any]]:
    """Dynamically import bench/landsea/envelope.py from this checkout."""
    env_path = REPO_ROOT / HOME_ENVELOPE_REL
    meta: Dict[str, Any] = {"source_path": HOME_ENVELOPE_REL, "dynamic_import": False}
    if not env_path.is_file():
        meta["error"] = "bench/landsea/envelope.py missing"
        return None, meta
    try:
        spec = importlib.util.spec_from_file_location("juniorhome_envelope_parity_home_envelope", env_path)
        if spec is None or spec.loader is None:
            meta["error"] = "spec_from_file_location failed"
            return None, meta
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        meta["dynamic_import"] = True
        meta["sha256"] = _sha(env_path)
        return mod, meta
    except Exception as exc:  # report, never repair
        meta["error"] = type(exc).__name__
        return None, meta


def _home_summary(mod: Optional[Any]) -> Dict[str, Any]:
    if mod is None:
        return {"readable": False}
    try:
        rep = mod.build_placement_envelope()
    except Exception as exc:
        return {"readable": False, "error": type(exc).__name__}
    placement = rep.get("placement") or {}
    flags = rep.get("flags") or {}
    return {
        "readable": True,
        "source_path": HOME_ENVELOPE_REL,
        "protocol": rep.get("protocol"),
        "rate": rep.get("rate"),
        "bind": rep.get("bind"),
        "c_kernel_owner": rep.get("c_kernel_owner"),
        "c_kernel_role": rep.get("c_kernel_role"),
        "reference_impl": rep.get("reference_impl"),
        "home_is_linux_kernel_tree": rep.get("home_is_linux_kernel_tree"),
        "land_is_c_kernel": rep.get("land_is_c_kernel"),
        "sea_is_c_kernel": rep.get("sea_is_c_kernel"),
        "sea_registry_slot": rep.get("sea_registry_slot"),
        "model_pull": rep.get("model_pull"),
        "watts_measured": rep.get("watts_measured"),
        "m4_claimed": flags.get("m4_claimed"),
        "no_svd": rep.get("no_svd"),
        "scaling_bounds": rep.get("scaling_bounds"),
        "layers": sorted((rep.get("layers") or {}).keys()),
        "placement": {
            d: {
                "default": row.get("default"),
                "required": row.get("required"),
                "optional": list(row.get("optional") or []),
                "c_kernel": row.get("c_kernel"),
            }
            for d, row in placement.items()
        },
        "selftest_close": rep.get("close"),
    }


def _goldend_file_from(candidate: Path) -> Optional[Path]:
    """Accept a goldend repo root, its src dir, or the compute_envelope.py file itself."""
    try:
        c = candidate.expanduser()
    except Exception:
        return None
    for p in (c / GOLDEND_ENVELOPE_REL, c / "goldend" / "compute_envelope.py", c):
        if p.is_file() and p.name == "compute_envelope.py":
            return p
    return None


def _locate_goldend(goldend_path: Optional[str]) -> Dict[str, Any]:
    """Find an already-present goldend compute_envelope.py. Never clones or downloads."""
    checked: List[str] = []
    if goldend_path:
        checked.append("explicit:goldend_path")
        f = _goldend_file_from(Path(goldend_path))
        return {"present": f is not None, "file": f, "via": "explicit_goldend_path", "checked": checked}
    env = os.environ.get(GOLDEND_ENV_VAR)
    if env:
        checked.append("env:" + GOLDEND_ENV_VAR)
        f = _goldend_file_from(Path(env))
        if f is not None:
            return {"present": True, "file": f, "via": "env:" + GOLDEND_ENV_VAR, "checked": checked}
    checked.append("importable:goldend.compute_envelope")
    try:
        spec = importlib.util.find_spec("goldend.compute_envelope")
    except Exception:
        spec = None
    if spec is not None and spec.origin and Path(spec.origin).is_file():
        return {"present": True, "file": Path(spec.origin), "via": "importable:goldend.compute_envelope",
                "checked": checked}
    for root in (REPO_ROOT.parent, REPO_ROOT.parent.parent):
        for name in ("goldend", "inspect-goldend"):
            checked.append("sibling:" + name)
            f = _goldend_file_from(root / name)
            if f is not None:
                return {"present": True, "file": f, "via": "sibling_checkout", "checked": checked}
    return {"present": False, "file": None, "via": None, "checked": checked}


def _module_literals(path: Path) -> Dict[str, Any]:
    """Read module-level literal assignments via ast (never executes the file)."""
    tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
    out: Dict[str, Any] = {}
    for node in tree.body:
        targets: List[ast.expr] = []
        value: Optional[ast.expr] = None
        if isinstance(node, ast.Assign):
            targets, value = list(node.targets), node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value = [node.target], node.value
        for t in targets:
            if isinstance(t, ast.Name) and value is not None:
                try:
                    out[t.id] = ast.literal_eval(value)
                except Exception:
                    pass
    return out


def _goldend_fields(lits: Dict[str, Any]) -> Dict[str, Any]:
    """Map goldend declarations onto Home field names; only declared fields are returned."""
    fields: Dict[str, Any] = {}
    if "PROTOCOL" in lits:
        fields["protocol"] = lits["PROTOCOL"]
    if "RATE" in lits:
        fields["rate"] = lits["RATE"]
    for k in ("BIND_HOST", "BIND"):
        if k in lits:
            fields["bind"] = lits[k]
            break
    if "C_KERNEL_OWNER" in lits:
        fields["c_kernel_owner"] = lits["C_KERNEL_OWNER"]
    flags = lits.get("FLAGS") if isinstance(lits.get("FLAGS"), dict) else {}
    for k in ("watts_measured", "model_pull", "home_is_linux_kernel_tree", "m4_claimed"):
        if k in flags:
            fields[k] = flags[k]
        elif k.upper() in lits:
            fields[k] = lits[k.upper()]
    placement = lits.get("PLACEMENT")
    if isinstance(placement, dict):
        for dom, row in placement.items():
            if not isinstance(row, dict):
                continue
            home_dom = "trit_inference" if dom == "trit_infer" else dom
            if "default" in row:
                fields["placement." + home_dom + ".default"] = row["default"]
            if "optional" in row:
                fields["placement." + home_dom + ".optional"] = list(row["optional"] or [])
    layers = lits.get("LAYERS")
    if isinstance(layers, dict):
        fields["layers"] = sorted(layers.keys())
    return fields


def _home_fields(summary: Dict[str, Any]) -> Dict[str, Any]:
    fields: Dict[str, Any] = {}
    for k in ("protocol", "rate", "bind", "c_kernel_owner", "watts_measured", "model_pull",
              "home_is_linux_kernel_tree", "m4_claimed", "layers"):
        if k in summary:
            fields[k] = summary[k]
    for dom, row in (summary.get("placement") or {}).items():
        fields["placement." + dom + ".default"] = row.get("default")
        fields["placement." + dom + ".optional"] = list(row.get("optional") or [])
    return fields


def envelope_parity_status(goldend_path: Optional[str] = None) -> Dict[str, Any]:
    """Read-only parity note. Reports drift per field; never syncs or repairs."""
    home_mod, home_meta = _load_home_envelope()
    home = _home_summary(home_mod)
    loc = _locate_goldend(goldend_path)

    out: Dict[str, Any] = dict(RULES)
    out.update({
        "field": "envelope_parity",
        "home_envelope": home_meta,
        "home": home,
        "goldend_present": bool(loc["present"]),
        "goldend_located_via": loc["via"],
        "goldend_checked": loc["checked"],
        "goldend_source": None,
        "goldend": None,
        "compared_fields": [],
        "not_declared_by_goldend": [],
        "diffs": [],
        "drift_detected": False,
    })

    if not home.get("readable"):
        out["status"] = "home_envelope_unreadable"
        return out

    if not loc["present"]:
        out["status"] = "goldend_not_present"
        out["note"] = ("goldend compute_envelope.py not importable and no local checkout found via "
                       "goldend_path / GOLDEND_REPO_PATH / sibling; nothing compared, nothing synced.")
        return out

    gfile: Path = loc["file"]
    before = _sha(gfile)
    out["goldend_source"] = {"file": gfile.name, "path_kind": loc["via"], "sha256": before, "read_via": "ast"}
    try:
        lits = _module_literals(gfile)
    except Exception as exc:
        out["status"] = "goldend_unreadable"
        out["goldend"] = {"readable": False, "error": type(exc).__name__}
        return out

    gfields = _goldend_fields(lits)
    hfields = _home_fields(home)
    compared: List[str] = []
    not_declared: List[str] = []
    diffs: List[Dict[str, Any]] = []
    for k in sorted(hfields):
        if k not in gfields:
            not_declared.append(k)
            continue
        compared.append(k)
        if hfields[k] != gfields[k]:
            diffs.append({"field": k, "home": hfields[k], "goldend": gfields[k]})
    out["goldend"] = {"readable": True, "declared_fields": gfields}
    out["compared_fields"] = compared
    out["not_declared_by_goldend"] = not_declared
    out["diffs"] = diffs
    out["drift_detected"] = bool(diffs)
    out["status"] = "parity_drift" if diffs else ("parity_ok" if compared else "goldend_unreadable")
    out["goldend_source"]["unchanged_after_read"] = _sha(gfile) == before
    out["home_envelope"]["unchanged_after_read"] = _sha(REPO_ROOT / HOME_ENVELOPE_REL) == home_meta.get("sha256")
    out["note"] = "Read-only comparison of shared declared fields; drift is reported, never synced or repaired."
    return out


if __name__ == "__main__":
    import json
    import sys

    arg = sys.argv[1] if len(sys.argv) > 1 else None
    print(json.dumps(envelope_parity_status(arg), indent=2, sort_keys=True))
