#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Continuous local telemetry rail: mcp x image/kernel x goldend-mce x agi.

Replaces snapshot-only probe polling with a continuous local sampling loop
(background thread, bounded ring buffer) that feeds:

  * alert history   - state transitions only (ok -> degraded -> critical ->
                      resolved), steady-state repeats deduplicated, UTC ISO-8601,
                      bounded in memory, optionally appended to a local JSONL.
  * guided recovery - deterministic, non-destructive guidance per degraded or
                      critical condition (reason, check, auto_safe, verify).
  * ledger rail     - append-only hash-chained goldend-osai-omega/1 receipts
                      (prev_hash -> entry_hash, pin, rate 0.05, flags false,
                      paper true) with verify_chain() tamper detection.
  * quant-brain     - deterministic ternary trit frame for JuniorQuant /
                      web3node / JuniorStock, paper-only risk gate
                      (allow_live_execution is always False).

Loopback HTTP (127.0.0.1 only; any other host refused at startup):
  GET /health
  GET /api/telemetry/snapshot
  GET /api/telemetry/stream            (text/event-stream SSE)
  GET /api/telemetry/stream?format=ndjson
  GET /api/telemetry/alerts
  GET /api/telemetry/recovery
  GET /api/telemetry/ledger
  GET /api/telemetry/quant

CLI: --selftest | --once | --serve --host 127.0.0.1 --port 8770 --interval 5

Pure stdlib, pure Python, no model downloads, no network beyond 127.0.0.1,
userspace only (kernel artifact booleans are read from disk, never faked).
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import importlib
import importlib.util
import json
import os
import platform
import shutil
import sys
import threading
import time
from collections import deque
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlsplit

PROTOCOL = "goldend-osai-omega/1"
RATE = 0.05
BIND_HOST = "127.0.0.1"
DEFAULT_PORT = 8770
I2SD_PORT = 8767
FLAGS: Dict[str, bool] = {
    "binding": False,
    "custodial": False,
    "model_pull": False,
    "mint": False,
    "socket": False,
    "paper": True,
}
PLANES = ("mcp", "image_kernel", "goldend_mce", "agi")
STATES = ("ok", "degraded", "critical")
STATE_TRIT = {"ok": 1, "degraded": 0, "critical": -1}
GENESIS = "0" * 64
REPO_ROOT = Path(__file__).resolve().parents[1]

MCP_STDIO_ENTRYPOINTS: Dict[str, Tuple[str, ...]] = {
    "goldend": ("trit_mcp/server_stdio.py", "kernel/trit_mcp/trit_mcp_server.py"),
    "JuniorLand": ("cad/deck_dfm_gate.py", "kernel/engines/omega_spatial_rail.py"),
    "JuniorSea": ("web3node/inference_viewports.py", "web3node/mce_node.py"),
    "web3node": ("web3node/mce_node.py", "web3node/adapters.py"),
}


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def pin(domain: str, name: str, relation: str) -> str:
    return hashlib.sha256(f"{domain}|{name}|{relation}".encode()).hexdigest()[:16]


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def envelope() -> Dict[str, Any]:
    return {
        "protocol": PROTOCOL,
        "rate": RATE,
        "bind": BIND_HOST,
        "userspace_only": True,
        "flags": dict(FLAGS),
    }


def require_loopback(host: str) -> str:
    if host != BIND_HOST:
        raise ValueError(f"telemetry rail binds {BIND_HOST} only, refused host {host!r}")
    return host


def _plane(name: str, status: str, checks: Dict[str, Any], reasons: List[str],
           **extra: Any) -> Dict[str, Any]:
    assert status in STATES, status
    out = {"plane": name, "status": status, "checks": checks, "reasons": reasons}
    out.update(extra)
    return out


def _compile_ok(path: Path) -> bool:
    try:
        compile(path.read_text(encoding="utf-8", errors="replace"), str(path.name), "exec")
        return True
    except (OSError, SyntaxError, ValueError):
        return False


# ---------------------------------------------------------------- probes

def probe_i2sd(host: str = BIND_HOST, port: int = I2SD_PORT, timeout: float = 0.4) -> Dict[str, Any]:
    """Loopback-only reachability of i2sd. Never contacts a non-loopback host."""
    if host != BIND_HOST:
        return {"reachable": False, "refused": True, "reason": "non_loopback_target"}
    try:
        conn = http.client.HTTPConnection(host, port, timeout=timeout)
        conn.request("GET", "/api/i2sd/health", headers={"Host": f"{host}:{port}"})
        resp = conn.getresponse()
        body = resp.read(65536)
        conn.close()
        data = json.loads(body or b"{}")
        return {"reachable": resp.status == 200, "http_status": resp.status,
                "protocol_ok": data.get("protocol") == PROTOCOL,
                "bind": data.get("bind")}
    except (OSError, ValueError, http.client.HTTPException):
        return {"reachable": False, "http_status": None, "protocol_ok": False}


def probe_mcp(root: Path = REPO_ROOT, i2sd_port: int = I2SD_PORT) -> Dict[str, Any]:
    checks: Dict[str, Any] = {}
    reasons: List[str] = []
    module_path = root / "ports" / "i2sd_server.py"
    module_ok = module_path.is_file() and _compile_ok(module_path)
    checks["i2sd_module_available"] = module_ok
    i2sd = probe_i2sd(port=i2sd_port)
    checks["i2sd_loopback"] = i2sd
    entry: Dict[str, Any] = {}
    for name, rels in MCP_STDIO_ENTRYPOINTS.items():
        found = [r for r in rels if (root / r).is_file()]
        compiles = [r for r in found if _compile_ok(root / r)]
        entry[name] = {"present": found, "compiles": compiles,
                       "ok": bool(found) and len(compiles) == len(found)}
    checks["mcp_stdio_entrypoints"] = entry
    def _has(m: str) -> bool:
        try:
            return importlib.util.find_spec(m) is not None
        except (ModuleNotFoundError, ValueError):
            return False
    checks["federation_packages"] = {
        "juniorland": _has("juniorland.touring_sim"),
        "juniorsea": _has("juniorsea.seacraft_sim"),
        "goldend": _has("goldend.muse_bridge"),
    }
    try:
        trinity_mod = importlib.import_module("ports.mcp_os_mce_rail")
        checks["trinity_mcp_tools"] = {
            "ready": True,
            "count": len(trinity_mod.as_mcp_tools()),
        }
    except Exception:
        checks["trinity_mcp_tools"] = {"ready": False, "count": 0}
    mcp_toml = root / ".trit" / "mcp.toml"
    toml_ok = False
    if mcp_toml.is_file():
        text = mcp_toml.read_text(encoding="utf-8", errors="replace")
        toml_ok = PROTOCOL in text and 'bind_host = "127.0.0.1"' in text
    checks["mcp_config_loopback"] = toml_ok

    if not module_ok:
        reasons.append("i2sd_module_missing")
    missing = [n for n, e in entry.items() if not e["ok"]]
    if missing:
        reasons.append("mcp_entrypoints_missing:" + ",".join(missing))
    if not toml_ok:
        reasons.append("mcp_config_not_loopback")
    if not i2sd.get("reachable"):
        reasons.append("i2sd_offline")
    if not module_ok or len(missing) == len(entry):
        status = "critical"
    elif reasons:
        status = "degraded"
    else:
        status = "ok"
    return _plane("mcp", status, checks, reasons,
                  online=bool(i2sd.get("reachable")) and status == "ok")


def _find_artifacts(root: Path, patterns: Tuple[str, ...], limit: int = 4000) -> List[str]:
    hits: List[str] = []
    seen = 0
    skip = {".git", "node_modules", "__pycache__", ".venv"}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in skip]
        for fn in filenames:
            seen += 1
            if seen > limit * 50:
                return hits
            low = fn.lower()
            if any(low.startswith(p) if p == "vmlinuz" else
                   (p in low) for p in patterns):
                hits.append(str(Path(dirpath, fn).relative_to(root)))
                if len(hits) >= 20:
                    return hits
    return hits


def probe_image_kernel(root: Path = REPO_ROOT) -> Dict[str, Any]:
    checks: Dict[str, Any] = {}
    reasons: List[str] = []
    kernel_dir = root / "kernel"
    kernel_tree = kernel_dir.is_dir()
    checks["kernel_tree"] = kernel_tree
    checks["kernel_tree_entries"] = len(list(kernel_dir.iterdir())) if kernel_tree else 0
    vmlinuz = _find_artifacts(root, ("vmlinuz",))
    iso = [p for p in _find_artifacts(root, (".iso",)) if p.lower().endswith(".iso")]
    ml_kem = _find_artifacts(root, ("ml_kem", "mlkem"))
    checks["vmlinuz"] = bool(vmlinuz)
    checks["iso"] = bool(iso)
    checks["ml_kem"] = bool(ml_kem)
    checks["artifacts"] = {"vmlinuz": vmlinuz, "iso": iso, "ml_kem": ml_kem}
    profiles: Dict[str, Any] = {}
    for name in ("junioros_618_full.json", "junioros_618_lean.json"):
        p = root / "config" / "image_profiles" / name
        if p.is_file():
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                tc = d.get("target_contract", {})
                profiles[name] = {"profile_id": d.get("profile_id"),
                                  "contract_vmlinuz": tc.get("vmlinuz"),
                                  "contract_iso": tc.get("iso"),
                                  "bind_host": d.get("bind_host")}
            except (OSError, ValueError):
                profiles[name] = {"error": "unreadable"}
    checks["image_profiles"] = profiles
    checks["running_kernel"] = platform.release()
    checks["platform"] = platform.system()
    # This process is always a userspace process; booting a kernel image is
    # never claimed. Artifact booleans above come from the filesystem only.
    checks["userspace_only"] = True
    checks["bios_kernel_boot"] = False
    try:
        c_mod = importlib.import_module("ports.compute_env")
        c_probe = c_mod.probe_compute_env()
        checks["compute_env"] = {
            "active_profile": c_probe.get("active_profile"),
            "available_profiles": c_probe.get("available_profiles", []),
            "c11_compile_ready": (c_probe.get("native_kernels") or {}).get("c11_compile_ready", False),
            "simd_flags": c_probe.get("simd_flags", []),
        }
    except Exception:
        checks["compute_env"] = {"active_profile": "portable_python", "c11_compile_ready": False}
    if not kernel_tree:
        reasons.append("kernel_tree_missing")
        status = "critical"
    else:
        bad_profiles = [n for n, v in profiles.items() if "error" in v]
        if bad_profiles:
            reasons.append("image_profile_unreadable:" + ",".join(bad_profiles))
        if not profiles:
            reasons.append("image_profiles_missing")
        status = "degraded" if reasons else "ok"
    return _plane("image_kernel", status, checks, reasons,
                  userspace_only=True, vmlinuz=bool(vmlinuz), iso=bool(iso),
                  ml_kem=bool(ml_kem), kernel_boundary="userspace")


def probe_goldend_mce(root: Path = REPO_ROOT) -> Dict[str, Any]:
    checks: Dict[str, Any] = {}
    reasons: List[str] = []
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    try:
        gp = importlib.import_module("ports.gaia_proto")
        hs = gp.handshake()
        flags = hs.get("flags", {})
        checks["gaia_proto"] = {
            "protocol_ok": hs.get("protocol") == PROTOCOL,
            "rate_ok": hs.get("rate") == RATE,
            "bind_ok": hs.get("bind") == BIND_HOST,
            "flags_false": bool(flags) and not any(flags.values()),
            "close_len_ok": len(str(hs.get("close", ""))) == 16,
        }
    except Exception as exc:  # honest failure, never raised to caller
        checks["gaia_proto"] = {"error": type(exc).__name__}
    try:
        tg = importlib.import_module("ports.trit_gates")
        rec = tg.gaia_receipt()
        checks["trit_gates"] = {
            "protocol_ok": tg.PROTOCOL == PROTOCOL and rec.get("protocol") == PROTOCOL,
            "rate_ok": tg.RATE == RATE,
            "trit_ok": [tg.trit(x) for x in (-1.0, 0.0, 1.0)] == [-1, 0, 1],
            "flags_false": not any(rec.get("flags", {"x": True}).values()),
        }
    except Exception as exc:
        checks["trit_gates"] = {"error": type(exc).__name__}
    rejected = False
    try:
        require_loopback("0.0.0.0")
    except ValueError:
        rejected = True
    checks["loopback_guard_rejects_0_0_0_0"] = rejected
    mce_files = {rel: (root / rel).is_file() for rel in
                 ("ports/osai/mce.py", "brain/mce_contract.py")}
    checks["mce_envelope_files"] = mce_files
    mce_ok = False
    try:
        mc = importlib.import_module("brain.mce_contract")
        mce_ok = callable(getattr(mc, "evaluate_mce_contract", None))
    except Exception as exc:
        checks["mce_contract_import_error"] = type(exc).__name__
    checks["mce_contract_ready"] = mce_ok
    try:
        trinity_mod = importlib.import_module("ports.mcp_os_mce_rail")
        checks["mcp_os_mce_rail_ready"] = callable(getattr(trinity_mod, "trinity_status", None))
    except Exception:
        checks["mcp_os_mce_rail_ready"] = False

    invariant_fail = []
    for key in ("gaia_proto", "trit_gates"):
        c = checks[key]
        if "error" in c or not all(v for k, v in c.items()):
            invariant_fail.append(key)
    if invariant_fail:
        reasons.append("protocol_invariant_failed:" + ",".join(invariant_fail))
    if not rejected:
        reasons.append("loopback_guard_failed")
    if not all(mce_files.values()) or not mce_ok:
        reasons.append("mce_envelope_not_ready")
    if invariant_fail or not rejected:
        status = "critical"
    elif reasons:
        status = "degraded"
    else:
        status = "ok"
    return _plane("goldend_mce", status, checks, reasons)


def _mem_headroom() -> Dict[str, Any]:
    info: Dict[str, Any] = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            k, _, v = line.partition(":")
            if k in ("MemTotal", "MemAvailable"):
                info[k] = int(v.strip().split()[0])
    except (OSError, ValueError, IndexError):
        pass
    if "MemTotal" in info and "MemAvailable" in info and info["MemTotal"]:
        info["available_ratio"] = round(info["MemAvailable"] / info["MemTotal"], 4)
    return info


def _thermal() -> Dict[str, Any]:
    temps: List[float] = []
    base = Path("/sys/class/thermal")
    if base.is_dir():
        for z in sorted(base.glob("thermal_zone*/temp")):
            try:
                temps.append(int(z.read_text().strip()) / 1000.0)
            except (OSError, ValueError):
                pass
    return {"sensors": len(temps), "max_c": max(temps) if temps else None}


def probe_agi(root: Path = REPO_ROOT) -> Dict[str, Any]:
    checks: Dict[str, Any] = {}
    reasons: List[str] = []
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    imports: Dict[str, Any] = {}
    for mod in ("ports.osai.juniorllm", "src.junioragi"):
        try:
            importlib.import_module(mod)
            imports[mod] = True
        except Exception as exc:
            imports[mod] = False
            imports[mod + ":error"] = type(exc).__name__
    checks["imports"] = imports
    budget: Dict[str, Any] = {"scale": "4B"}
    try:
        jl = importlib.import_module("ports.osai.juniorllm.engine")
        flip = jl.flip_scale("4B")
        budget.update({
            "total_params": flip["total_params"],
            "model_tq2_gib": flip["model_tq2_gib"],
            "residency_32k_gib": flip["residency_32k_gib"],
            "accepted": flip["accepted"],
            "model_pull": False,
        })
    except Exception as exc:
        budget["error"] = type(exc).__name__
    checks["scale_flip_budget"] = budget
    mem = _mem_headroom()
    thermal = _thermal()
    try:
        load1 = os.getloadavg()[0]
    except (OSError, AttributeError):
        load1 = 0.0
    cpus = os.cpu_count() or 1
    try:
        disk = shutil.disk_usage(root)
        disk_free_ratio = round(disk.free / disk.total, 4) if disk.total else None
    except OSError:
        disk_free_ratio = None
    head = {"mem": mem, "thermal": thermal, "load1": round(load1, 3), "cpus": cpus,
            "load_per_cpu": round(load1 / cpus, 3), "disk_free_ratio": disk_free_ratio}
    checks["headroom"] = head
    try:
        gaw = importlib.import_module("ports.goldend_agi_workflow")
        g_st = gaw.agi_status(prefer_federated=True)
        checks["goldend_agi_workflow"] = {
            "ok": g_st["ok"],
            "mode": g_st["mode"],
            "progression": g_st["ladder"]["progression"],
            "external_compute_required_for_4b": g_st["external_compute_required_for_4b"],
            "inference_math_parity_ok": g_st["inference_math_parity"]["ok"],
            "ledger_verified": g_st["ledger"]["verified"],
            "model_pull": False,
            "close": g_st["close"],
        }
    except Exception as exc:
        checks["goldend_agi_workflow"] = {"ok": False, "error": type(exc).__name__}

    failed_imports = [m for m in ("ports.osai.juniorllm", "src.junioragi") if not imports[m]]
    if failed_imports:
        reasons.append("import_failed:" + ",".join(failed_imports))
    if "error" in budget:
        reasons.append("scale_flip_budget_unavailable")
    pressure_crit = False
    ratio = mem.get("available_ratio")
    if ratio is not None and ratio < 0.05:
        reasons.append("memory_headroom_critical")
        pressure_crit = True
    elif ratio is not None and ratio < 0.15:
        reasons.append("memory_headroom_low")
    if thermal["max_c"] is not None and thermal["max_c"] >= 95:
        reasons.append("thermal_critical")
        pressure_crit = True
    elif thermal["max_c"] is not None and thermal["max_c"] >= 85:
        reasons.append("thermal_high")
    if head["load_per_cpu"] > 4.0:
        reasons.append("load_critical")
        pressure_crit = True
    elif head["load_per_cpu"] > 1.5:
        reasons.append("load_high")
    if disk_free_ratio is not None and disk_free_ratio < 0.02:
        reasons.append("disk_headroom_low")
    if "residency_32k_gib" in budget and "MemAvailable" in mem:
        avail_gib = mem["MemAvailable"] * 1024 / 2**30
        budget["fits_available_memory"] = budget["residency_32k_gib"] <= avail_gib
        if not budget["fits_available_memory"]:
            reasons.append("4b_budget_exceeds_available_memory")
    if len(failed_imports) == 2 or pressure_crit:
        status = "critical"
    elif reasons:
        status = "degraded"
    else:
        status = "ok"
    return _plane("agi", status, checks, reasons)


PROBES: Dict[str, Callable[..., Dict[str, Any]]] = {
    "mcp": probe_mcp,
    "image_kernel": probe_image_kernel,
    "goldend_mce": probe_goldend_mce,
    "agi": probe_agi,
}


def trit_score_span() -> Dict[str, Any]:
    """Additive read-only canonical Winsor-P95 I2_S trit_score probe (kernel/bench/trit_score_filter.py).

    Reported beside the four planes so plane states, alert history and the quant vector keep their shape."""
    try:
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        tsf = importlib.import_module("kernel.bench.trit_score_filter")
        land = tsf.execute("land")
        sea = tsf.execute("sea")
        ok = bool(land.get("ok") and sea.get("ok") and land.get("parity_vs_l0", {}).get("exact") is not False)
        return {
            **envelope(),
            "plane": "trit_score",
            "status": "ok" if ok else "degraded",
            "trit": 1 if ok else 0,
            "layer_used": land.get("layer_used"),
            "kept": land.get("kept"),
            "total": land.get("total"),
            "land_close": land.get("close"),
            "sea_close": sea.get("close"),
            "canonical_i2s": True,
        }
    except Exception as exc:
        return {**envelope(), "plane": "trit_score", "status": "degraded", "trit": 0, "error": type(exc).__name__}


def horizon_pack80_span() -> Dict[str, Any]:
    """Additive read-only Pack 80 horizon trit-pack scoring/filtering/inference math span.

    Reported beside the four planes so plane states, alert history and the quant vector keep their shape."""
    try:
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from kernel.bench import horizon_trit_math

        st = horizon_trit_math.pack80_status()
        ok = bool(st.get("ok")) and all((st.get("parity") or {}).values())
        return {
            **envelope(),
            "plane": "horizon_pack80",
            "status": "ok" if ok else "degraded",
            "trit": 1 if ok else 0,
            "close": st.get("close"),
            "recommended_view": (st.get("stellation") or {}).get("recommended_view"),
            "retrieval_index_separate": bool((st.get("memsys") or {}).get("retrieval_index_separate")),
        }
    except Exception as exc:
        return {**envelope(), "plane": "horizon_pack80", "status": "degraded", "trit": 0, "error": type(exc).__name__}


def tritpack_span() -> Dict[str, Any]:
    """Additive read-only Inference & TritPack Interconnect + LandvsSea C11 parity probe.

    Reported beside the four planes so plane states, alert history and the quant vector keep their shape."""
    try:
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from kernel.ui import desktop_server

        st = desktop_server.build_tritpack_status()
        probe = st.get("landsea_c_accelerator") or {}
        tsf = st.get("trit_score_filter") or {}
        ok = bool(st.get("ok"))
        return {
            **envelope(),
            "plane": "tritpack",
            "status": "ok" if ok else "degraded",
            "trit": 1 if ok else 0,
            "engine": probe.get("engine"),
            "parity_checked": bool(probe.get("parity_checked")),
            "rollout_parity_exact": bool(probe.get("rollout_parity_exact")),
            "max_dev": probe.get("max_dev"),
            "c_kernel_owner": st.get("c_kernel_owner", "goldend"),
            "land_close": (tsf.get("land") or {}).get("close"),
            "sea_close": (tsf.get("sea") or {}).get("close"),
            "sea_slot_present": (st.get("pin_registry") or {}).get("sea_slot_present"),
            "slot26_present": (st.get("pin_registry") or {}).get("slot26_present"),
        }
    except Exception as exc:
        return {**envelope(), "plane": "tritpack", "status": "degraded", "trit": 0, "error": type(exc).__name__}


def land_sea_span() -> Dict[str, Any]:
    """Additive JuniorLand vs JuniorSea span health (ports/landsea_bridge.py).

    Reported beside the four planes, never inside them, so plane states,
    alert history and the quant vector keep their existing shape."""
    try:
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        return importlib.import_module("ports.landsea_bridge").bridge_telemetry_frame()
    except Exception as exc:
        return {**envelope(), "plane": "land_sea", "status": "degraded", "trit": 0,
                "error": type(exc).__name__}


# ---------------------------------------------------------------- recovery

# condition -> (reason, check, verify); expanded into RECOVERY below.
_RECOVERY_ROWS: Tuple[Tuple[str, str, str, str], ...] = (
    ("i2sd_module_missing", "ports/i2sd_server.py is missing or does not compile.",
     "python3 -m py_compile ports/i2sd_server.py", "python3 ports/i2sd_server.py --selftest"),
    ("mcp_entrypoints_missing", "One or more local MCP stdio entrypoints are missing or fail to compile.",
     "ls trit_mcp/server_stdio.py kernel/trit_mcp/trit_mcp_server.py web3node/mce_node.py", "python3 -m py_compile trit_mcp/server_stdio.py"),
    ("mcp_config_not_loopback", ".trit/mcp.toml is missing or does not pin goldend-osai-omega/1 to 127.0.0.1.",
     "grep -n 'bind_host' .trit/mcp.toml", "grep -n 'goldend-osai-omega/1' .trit/mcp.toml"),
    ("i2sd_offline", "i2sd is not answering on 127.0.0.1:8767 (module present, daemon not running).",
     "python3 ports/i2sd_server.py --selftest", "curl -s http://127.0.0.1:8767/api/i2sd/health"),
    ("kernel_tree_missing", "The kernel/ tree is missing from this checkout.",
     "ls kernel", "test -d kernel && echo kernel_tree_ok"),
    ("image_profile_unreadable", "A Linux 6.18 image profile JSON could not be parsed.",
     "python3 -m json.tool config/image_profiles/junioros_618_full.json", "python3 ports/telemetry_rail.py --once"),
    ("image_profiles_missing", "No Linux 6.18 image profiles found under config/image_profiles/.",
     "ls config/image_profiles", "python3 ports/telemetry_rail.py --once"),
    ("protocol_invariant_failed", "ports/gaia_proto.py or ports/trit_gates.py broke a goldend-osai-omega/1 invariant.",
     "python3 ports/gaia_proto.py && python3 ports/trit_gates.py", "python3 ports/telemetry_rail.py --selftest"),
    ("loopback_guard_failed", "The loopback guard accepted 0.0.0.0.",
     "python3 ports/telemetry_rail.py --selftest", "python3 -m kernel.ui.loopback_guard --selftest"),
    ("mce_envelope_not_ready", "MCE envelope files or brain.mce_contract are not importable.",
     "python3 -c 'import brain.mce_contract as m; print(callable(m.evaluate_mce_contract))'", "python3 -m brain.mce_contract --selftest"),
    ("import_failed", "ports/osai/juniorllm or src/junioragi failed to import.",
     "python3 -c 'import ports.osai.juniorllm, src.junioragi'", "python3 -m unittest ports.osai.juniorllm.tests.test_engine"),
    ("scale_flip_budget_unavailable", "The 4B scale-flip budget envelope could not be computed.",
     "python3 -m unittest ports.osai.juniorllm.tests.test_scale_flip", "python3 ports/telemetry_rail.py --once"),
    ("memory_headroom_critical", "Available memory is below 5%.",
     "grep -E 'MemAvailable|MemTotal' /proc/meminfo", "python3 ports/telemetry_rail.py --once"),
    ("memory_headroom_low", "Available memory is below 15%.",
     "grep -E 'MemAvailable|MemTotal' /proc/meminfo", "python3 ports/telemetry_rail.py --once"),
    ("thermal_critical", "A thermal zone reports 95 C or higher.",
     "cat /sys/class/thermal/thermal_zone*/temp", "python3 ports/telemetry_rail.py --once"),
    ("thermal_high", "A thermal zone reports 85 C or higher.",
     "cat /sys/class/thermal/thermal_zone*/temp", "python3 ports/telemetry_rail.py --once"),
    ("load_critical", "1-minute load exceeds 4x CPU count.",
     "uptime", "python3 ports/telemetry_rail.py --once"),
    ("load_high", "1-minute load exceeds 1.5x CPU count.",
     "uptime", "python3 ports/telemetry_rail.py --once"),
    ("disk_headroom_low", "Free disk is below 2%.",
     "df -h .", "python3 ports/telemetry_rail.py --once"),
    ("4b_budget_exceeds_available_memory", "The 4B ternary residency estimate exceeds available memory.",
     "grep MemAvailable /proc/meminfo", "python3 ports/telemetry_rail.py --once"),
    ("probe_exception", "A probe raised an unexpected exception.",
     "python3 ports/telemetry_rail.py --once", "python3 ports/telemetry_rail.py --selftest"),
)
RECOVERY: Dict[str, Dict[str, Any]] = {
    k: {"reason": r, "check": c, "verify": v} for k, r, c, v in _RECOVERY_ROWS}



def guided_recovery(planes: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    plans: List[Dict[str, Any]] = []
    for name in PLANES:
        p = planes.get(name)
        if not p or p["status"] == "ok":
            continue
        for raw in p["reasons"]:
            key = raw.split(":", 1)[0]
            base = RECOVERY.get(key, {
                "reason": f"Unmapped condition {raw}.",
                "check": "python3 ports/telemetry_rail.py --once",
                "verify": "python3 ports/telemetry_rail.py --selftest"})
            plans.append({
                "plane": name,
                "status": p["status"],
                "condition": raw,
                "reason": base["reason"],
                "check": base["check"],
                "command": base["check"],
                "auto_safe": False,
                "destructive": False,
                "model_pull": False,
                "verify": base["verify"],
                "pin": pin("telemetry", name, key),
            })
    return plans


# ---------------------------------------------------------------- ledger

class Ledger:
    """Append-only hash-chained goldend-osai-omega/1 receipts."""

    def __init__(self, path: Optional[Path] = None, maxlen: int = 1024) -> None:
        self.path = Path(path) if path else None
        self.entries: Deque[Dict[str, Any]] = deque(maxlen=maxlen)
        self.count = 0
        self.head = GENESIS
        self._lock = threading.Lock()
        if self.path and self.path.is_file():
            rows = [json.loads(l) for l in self.path.read_text().splitlines() if l.strip()]
            if rows:
                self.head = rows[-1]["entry_hash"]
                self.count = rows[-1]["seq"]
                self.entries.extend(rows[-maxlen:])

    @staticmethod
    def entry_hash(entry: Dict[str, Any]) -> str:
        body = {k: v for k, v in entry.items() if k != "entry_hash"}
        return hashlib.sha256(canonical_json(body).encode()).hexdigest()

    def append(self, kind: str, payload: Dict[str, Any], ts: Optional[str] = None) -> Dict[str, Any]:
        with self._lock:
            self.count += 1
            entry = {
                **envelope(),
                "kind": kind,
                "seq": self.count,
                "ts": ts or utc_now(),
                "pin": pin("ledger", kind, PROTOCOL),
                "payload": payload,
                "prev_hash": self.head,
            }
            entry["entry_hash"] = self.entry_hash(entry)
            self.head = entry["entry_hash"]
            self.entries.append(entry)
            if self.path:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as fh:
                    fh.write(canonical_json(entry) + "\n")
            return dict(entry)

    def recent(self, limit: int = 20) -> List[Dict[str, Any]]:
        return [dict(e) for e in list(self.entries)[-limit:]]

    def all_rows(self) -> List[Dict[str, Any]]:
        if self.path and self.path.is_file():
            return [json.loads(l) for l in self.path.read_text().splitlines() if l.strip()]
        return [dict(e) for e in self.entries]

    def verify(self) -> Dict[str, Any]:
        return verify_chain(self.all_rows())


def verify_chain(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    prev = GENESIS
    prev_seq: Optional[int] = None
    for i, r in enumerate(rows):
        if r.get("prev_hash") != prev:
            return {"ok": False, "length": len(rows), "broken_at": i, "error": "prev_hash_mismatch"}
        if r.get("entry_hash") != Ledger.entry_hash(r):
            return {"ok": False, "length": len(rows), "broken_at": i, "error": "entry_hash_mismatch"}
        if prev_seq is not None and r.get("seq") != prev_seq + 1:
            return {"ok": False, "length": len(rows), "broken_at": i, "error": "seq_gap"}
        flags = r.get("flags", {})
        if (r.get("protocol") != PROTOCOL or r.get("rate") != RATE
                or flags.get("paper") is not True
                or any(v for k, v in flags.items() if k != "paper")):
            return {"ok": False, "length": len(rows), "broken_at": i, "error": "invariant_violation"}
        prev = r["entry_hash"]
        prev_seq = r.get("seq")
    return {"ok": True, "length": len(rows), "head": prev, "broken_at": None}


# ---------------------------------------------------------------- quant brain

def quant_signal(planes: Dict[str, Dict[str, Any]], open_alerts: int = 0) -> Dict[str, Any]:
    trits = [STATE_TRIT[planes[n]["status"]] if n in planes else -1 for n in PLANES]
    if any(t == -1 for t in trits) or open_alerts >= 3:
        pressure = -1
    elif any(t == 0 for t in trits) or open_alerts > 0:
        pressure = 0
    else:
        pressure = 1
    vector = trits + [pressure]
    score = round(sum(vector) / len(vector), 4)
    if -1 in vector:
        regime = "halt"
    elif 0 in vector:
        regime = "caution"
    else:
        regime = "healthy"
    confidence = round((score + 1) / 2, 4)
    codes = {0: 0, 1: 1, -1: 2}
    pack = 0
    for i, t in enumerate(vector):
        pack |= codes[t] << (2 * i)
    return {
        **envelope(),
        "schema": "juniorquant.telemetry_signal/1",
        "consumers": ["JuniorQuant", "web3node", "JuniorStock"],
        "planes": list(PLANES),
        "trits": trits,
        "alert_pressure_trit": pressure,
        "vector": vector,
        "trit_labels": {n: planes[n]["status"] if n in planes else "missing" for n in PLANES},
        "score": score,
        "confidence": confidence,
        "regime": regime,
        "gaia_i2s_hex": f"{pack:04x}"[:((len(vector) + 3) // 4) * 2],
        "open_alerts": open_alerts,
        "paper_only": True,
        "risk_gate": {
            "allow_paper_step": regime != "halt",
            "allow_live_execution": False,
            "paper_only": True,
        },
        "pin": pin("quant", "telemetry_signal", "".join(str(t) for t in vector)),
    }


# ---------------------------------------------------------------- alerts

class AlertHistory:
    def __init__(self, maxlen: int = 512, path: Optional[Path] = None) -> None:
        self.events: Deque[Dict[str, Any]] = deque(maxlen=maxlen)
        self.state: Dict[str, str] = {n: "ok" for n in PLANES}
        self.open: Dict[str, Dict[str, Any]] = {}
        self.deduped = 0
        self.samples = 0
        self.path = Path(path) if path else None
        self._seq = 0
        self._lock = threading.Lock()

    def _emit(self, plane: str, frm: str, to: str, transition: str, ts: str,
              reasons: List[str]) -> Dict[str, Any]:
        self._seq += 1
        ev = {"id": self._seq, "ts": ts, "plane": plane, "from": frm, "to": to,
              "transition": transition, "reasons": list(reasons),
              "pin": pin("alert", plane, transition)}
        self.events.append(ev)
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(canonical_json(ev) + "\n")
        return ev

    def observe(self, planes: Dict[str, Dict[str, Any]], ts: str) -> List[Dict[str, Any]]:
        new: List[Dict[str, Any]] = []
        with self._lock:
            self.samples += 1
            for name in PLANES:
                if name not in planes:
                    continue
                cur = planes[name]["status"]
                prev = self.state[name]
                if cur == prev:
                    self.deduped += 1
                    continue
                if cur == "ok":
                    transition = "resolved"
                    self.open.pop(name, None)
                else:
                    transition = f"{prev}->{cur}"
                    self.open[name] = {"plane": name, "status": cur, "since": ts,
                                       "reasons": list(planes[name]["reasons"])}
                new.append(self._emit(name, prev, cur, transition, ts, planes[name]["reasons"]))
                self.state[name] = cur
        return new

    def snapshot(self, limit: int = 100) -> Dict[str, Any]:
        with self._lock:
            return {
                "active": [dict(v) for v in self.open.values()],
                "history": [dict(e) for e in list(self.events)[-limit:]],
                "history_count": len(self.events),
                "deduped_repeats": self.deduped,
                "samples": self.samples,
                "state": dict(self.state),
            }


# ---------------------------------------------------------------- engine

class TelemetryEngine:
    def __init__(self, root: Path = REPO_ROOT, interval: float = 5.0, ring_size: int = 256,
                 history_path: Optional[Path] = None, ledger_path: Optional[Path] = None,
                 probes: Optional[Dict[str, Callable[[], Dict[str, Any]]]] = None,
                 ledger_every_tick: bool = False) -> None:
        self.root = Path(root)
        self.interval = max(0.05, float(interval))
        self.ring: Deque[Dict[str, Any]] = deque(maxlen=ring_size)
        self.alerts = AlertHistory(path=history_path)
        self.ledger = Ledger(path=ledger_path)
        self.ledger_every_tick = ledger_every_tick
        self.probes = probes or {
            "mcp": lambda: probe_mcp(self.root),
            "image_kernel": lambda: probe_image_kernel(self.root),
            "goldend_mce": lambda: probe_goldend_mce(self.root),
            "agi": lambda: probe_agi(self.root),
        }
        self.tick = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._cond = threading.Condition()

    def sample_once(self) -> Dict[str, Any]:
        planes: Dict[str, Dict[str, Any]] = {}
        for name in PLANES:
            fn = self.probes.get(name)
            try:
                planes[name] = fn() if fn else _plane(name, "critical", {}, ["probe_exception"])
            except Exception as exc:
                planes[name] = _plane(name, "critical", {"error": type(exc).__name__},
                                      ["probe_exception"])
        ts = utc_now()
        transitions = self.alerts.observe(planes, ts)
        with self._lock:
            self.tick += 1
            tick = self.tick
        open_alerts = len(self.alerts.open)
        quant = quant_signal(planes, open_alerts)
        recovery = guided_recovery(planes)
        overall = ("critical" if any(p["status"] == "critical" for p in planes.values())
                   else "degraded" if any(p["status"] == "degraded" for p in planes.values())
                   else "ok")
        ledger_entry = None
        if transitions or self.ledger_every_tick or self.ledger.count == 0:
            ledger_entry = self.ledger.append("telemetry_tick" if not transitions else "alert_transition", {
                "tick": tick,
                "overall": overall,
                "states": {n: planes[n]["status"] for n in PLANES},
                "transitions": [{k: t[k] for k in ("plane", "from", "to", "transition")} for t in transitions],
                "quant_vector": quant["vector"],
                "regime": quant["regime"],
            }, ts=ts)
        snap = {
            **envelope(),
            "tick": tick,
            "ts": ts,
            "overall": overall,
            "planes": planes,
            "transitions": transitions,
            "open_alerts": open_alerts,
            "recovery": recovery,
            "quant": quant,
            "ledger_head": self.ledger.head,
            "ledger_seq": self.ledger.count,
            "ledger_appended": ledger_entry["seq"] if ledger_entry else None,
            "land_sea": land_sea_span(),
            "trit_score": trit_score_span(),
            "tritpack": tritpack_span(),
            "horizon_pack80": horizon_pack80_span(),
        }
        with self._lock:
            self.ring.append(snap)
        with self._cond:
            self._cond.notify_all()
        return snap

    def latest(self) -> Dict[str, Any]:
        with self._lock:
            if self.ring:
                return self.ring[-1]
        return self.sample_once()

    def history(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self.ring)[-limit:]

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.sample_once()
            except Exception:
                pass
            self._stop.wait(self.interval)

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="telemetry-rail", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread:
            self._thread.join(timeout=timeout)
            self._thread = None

    @property
    def running(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    def wait_for_tick(self, after: int, timeout: float) -> Optional[Dict[str, Any]]:
        deadline = time.monotonic() + timeout
        with self._cond:
            while True:
                with self._lock:
                    if self.ring and self.ring[-1]["tick"] > after:
                        return self.ring[-1]
                remaining = deadline - time.monotonic()
                if remaining <= 0 or self._stop.is_set():
                    return None
                self._cond.wait(remaining)


# ---------------------------------------------------------------- http

LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "[::1]"}


def _host_ok(value: Optional[str]) -> bool:
    if not value:
        return False
    host = value.strip().lower()
    if host.startswith("["):
        host = host.split("]", 1)[0] + "]"
    else:
        host = host.split(":", 1)[0]
    return host in LOOPBACK_HOSTS


def make_handler(engine: TelemetryEngine, port_box: Dict[str, int], stream_interval: float):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "juniorhome-telemetry-rail/1"

        def log_message(self, *args: Any) -> None:
            pass

        def _json(self, status: int, payload: Dict[str, Any]) -> None:
            raw = json.dumps(payload, sort_keys=True).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(raw)

        def _guard(self) -> bool:
            if not _host_ok(self.headers.get("Host")):
                self._json(403, {"ok": False, "error": "host_not_loopback"})
                return False
            origin = self.headers.get("Origin")
            if origin:
                o = urlsplit(origin)
                if o.scheme != "http" or (o.hostname or "") not in ("127.0.0.1", "localhost", "::1"):
                    self._json(403, {"ok": False, "error": "origin_not_loopback"})
                    return False
            return True

        def _stream(self, query: Dict[str, List[str]]) -> None:
            ndjson = (query.get("format", ["sse"])[0] == "ndjson")
            try:
                limit = int(query.get("limit", ["0"])[0])
            except ValueError:
                limit = 0
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson" if ndjson else "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            sent = 0
            last = 0
            snap = engine.latest()
            try:
                while True:
                    if snap is not None and snap["tick"] != last:
                        last = snap["tick"]
                        body = canonical_json({
                            "tick": snap["tick"], "ts": snap["ts"], "overall": snap["overall"],
                            "states": {n: snap["planes"][n]["status"] for n in PLANES},
                            "transitions": snap["transitions"],
                            "quant": snap["quant"]["vector"],
                            "regime": snap["quant"]["regime"],
                            "ledger_head": snap["ledger_head"],
                            "protocol": PROTOCOL,
                        })
                        if ndjson:
                            self.wfile.write((body + "\n").encode())
                        else:
                            self.wfile.write(f"id: {last}\nevent: telemetry\ndata: {body}\n\n".encode())
                        self.wfile.flush()
                        sent += 1
                        if limit and sent >= limit:
                            return
                    nxt = engine.wait_for_tick(last, stream_interval)
                    if nxt is None:
                        if engine._stop.is_set():
                            return
                        if not ndjson:
                            self.wfile.write(b": keepalive\n\n")
                            self.wfile.flush()
                        snap = None
                    else:
                        snap = nxt
            except (BrokenPipeError, ConnectionResetError, OSError):
                return

        def do_GET(self) -> None:  # noqa: N802
            if not self._guard():
                return
            parts = urlsplit(self.path)
            path = parts.path.rstrip("/") or "/"
            query = parse_qs(parts.query)
            if path == "/health":
                self._json(200, {**envelope(), "ok": True, "service": "telemetry_rail",
                                 "port": port_box["port"], "running": engine.running,
                                 "tick": engine.tick})
            elif path == "/api/telemetry/snapshot":
                self._json(200, engine.latest())
            elif path == "/api/telemetry/stream":
                self._stream(query)
            elif path == "/api/telemetry/alerts":
                self._json(200, {**envelope(), **engine.alerts.snapshot()})
            elif path == "/api/telemetry/recovery":
                snap = engine.latest()
                self._json(200, {**envelope(), "tick": snap["tick"], "overall": snap["overall"],
                                 "plans": snap["recovery"], "auto_execute": False})
            elif path == "/api/telemetry/ledger":
                self._json(200, {**envelope(), "head": engine.ledger.head,
                                 "seq": engine.ledger.count,
                                 "entries": engine.ledger.recent(50),
                                 "integrity": engine.ledger.verify()})
            elif path == "/api/telemetry/quant":
                self._json(200, engine.latest()["quant"])
            else:
                self._json(404, {"ok": False, "error": "not_found"})

        def do_POST(self) -> None:  # noqa: N802
            if self._guard():
                self._json(405, {"ok": False, "error": "read_only"})

    return Handler


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def serve(engine: TelemetryEngine, host: str = BIND_HOST, port: int = DEFAULT_PORT,
          stream_interval: Optional[float] = None) -> ThreadingHTTPServer:
    require_loopback(host)
    port_box = {"port": port}
    server = _Server((BIND_HOST, port), make_handler(
        engine, port_box, stream_interval or max(1.0, engine.interval)))
    port_box["port"] = server.server_address[1]
    return server


# ---------------------------------------------------------------- selftest / cli

def _scripted_probes(script: List[Dict[str, str]]) -> Dict[str, Callable[[], Dict[str, Any]]]:
    idx = {"i": 0}

    def make(name: str) -> Callable[[], Dict[str, Any]]:
        def fn() -> Dict[str, Any]:
            step = script[min(idx["i"], len(script) - 1)]
            st = step[name]
            return _plane(name, st, {}, [] if st == "ok" else [f"{name}_scripted"])
        return fn

    probes = {n: make(n) for n in PLANES}
    probes["_idx"] = idx  # type: ignore[assignment]
    return probes


def run_selftest() -> Dict[str, Any]:
    import tempfile
    checks: Dict[str, bool] = {}
    real = {n: PROBES[n]() for n in PLANES}
    checks["four_planes"] = all(real[n]["status"] in STATES for n in PLANES)
    checks["userspace_only"] = real["image_kernel"]["userspace_only"] is True
    try:
        require_loopback("0.0.0.0")
        checks["rejects_0_0_0_0"] = False
    except ValueError:
        checks["rejects_0_0_0_0"] = True

    script = [
        {"mcp": "ok", "image_kernel": "ok", "goldend_mce": "ok", "agi": "ok"},
        {"mcp": "ok", "image_kernel": "ok", "goldend_mce": "ok", "agi": "ok"},
        {"mcp": "degraded", "image_kernel": "ok", "goldend_mce": "ok", "agi": "ok"},
        {"mcp": "critical", "image_kernel": "ok", "goldend_mce": "ok", "agi": "degraded"},
        {"mcp": "ok", "image_kernel": "ok", "goldend_mce": "ok", "agi": "ok"},
    ]
    probes = _scripted_probes(script)
    idx = probes.pop("_idx")
    with tempfile.TemporaryDirectory() as td:
        eng = TelemetryEngine(interval=0.05, probes=probes,
                              history_path=Path(td) / "alerts.jsonl",
                              ledger_path=Path(td) / "ledger.jsonl")
        snaps = []
        for i in range(len(script)):
            idx["i"] = i
            snaps.append(eng.sample_once())
        hist = eng.alerts.snapshot()
        trans = [e["transition"] for e in hist["history"]]
        checks["transitions"] = trans == ["ok->degraded", "degraded->critical",
                                          "ok->degraded", "resolved", "resolved"]
        checks["dedupe"] = hist["deduped_repeats"] >= 4
        checks["recovery_non_destructive"] = all(
            (not p["destructive"]) and p["auto_safe"] is False for s in snaps for p in s["recovery"])
        checks["ledger_chain"] = eng.ledger.verify()["ok"] and eng.ledger.count >= 4
        rows = eng.ledger.all_rows()
        rows[1]["payload"]["overall"] = "tampered"
        checks["tamper_detected"] = not verify_chain(rows)["ok"]
        q = snaps[3]["quant"]
        checks["quant_halt"] = q["regime"] == "halt" and q["risk_gate"]["allow_paper_step"] is False
        checks["quant_live_false"] = all(s["quant"]["risk_gate"]["allow_live_execution"] is False for s in snaps)
        checks["quant_healthy"] = snaps[0]["quant"]["trits"] == [1, 1, 1, 1]

        eng.start()
        server = serve(eng, port=0)
        port = server.server_address[1]
        th = threading.Thread(target=server.serve_forever, daemon=True)
        th.start()

        def get(path: str, headers: Optional[Dict[str, str]] = None) -> Tuple[int, bytes, str]:
            conn = http.client.HTTPConnection(BIND_HOST, port, timeout=5)
            h = {"Host": f"{BIND_HOST}:{port}"}
            h.update(headers or {})
            conn.request("GET", path, headers=h)
            r = conn.getresponse()
            data = r.read()
            ct = r.getheader("Content-Type") or ""
            conn.close()
            return r.status, data, ct

        try:
            for ep in ("/health", "/api/telemetry/snapshot", "/api/telemetry/alerts",
                       "/api/telemetry/recovery", "/api/telemetry/ledger", "/api/telemetry/quant"):
                s, body, _ = get(ep)
                checks["http" + ep] = s == 200 and isinstance(json.loads(body), dict)
            s, body, ct = get("/api/telemetry/stream?limit=2")
            checks["sse"] = s == 200 and ct.startswith("text/event-stream") and body.count(b"event: telemetry") == 2
            s, body, ct = get("/api/telemetry/stream?format=ndjson&limit=2")
            lines = [json.loads(l) for l in body.decode().splitlines() if l.strip()]
            checks["ndjson"] = s == 200 and ct.startswith("application/x-ndjson") and len(lines) == 2
            s, _, _ = get("/health", {"Host": "rebind.example:80"})
            checks["rebind_403"] = s == 403
            try:
                serve(eng, host="0.0.0.0", port=0)
                checks["serve_rejects_0_0_0_0"] = False
            except ValueError:
                checks["serve_rejects_0_0_0_0"] = True
        finally:
            server.shutdown()
            server.server_close()
            eng.stop()
            th.join(timeout=5)
    ok = all(checks.values())
    return {"ok": ok, **envelope(), "checks": checks,
            "real_plane_status": {n: real[n]["status"] for n in PLANES}}


def trit_score_receipt() -> Dict[str, Any]:
    """Read-only trit score receipt: the exact payload GET /api/trit/status and the
    trinity_trit_score MCP tool return (same build_trit_status() builder, no duplicate math).

    Works standalone with or without kernel/bench/trit_desktop_payload.py.
    No daemon, no HID, no equity path, no writes.
    """
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from kernel.ui import desktop_server

    payload = desktop_server.build_trit_status()
    lines = list(payload.get("telemetry_lines") or [])
    runtimes = {
        str(row.get("runtime")): row.get("module_count")
        for row in payload.get("runtime_details") or []
        if isinstance(row, dict)
    }
    return {
        "ok": bool(payload.get("ok")),
        **envelope(),
        "kind": "read_only_trit_score_receipt",
        "read_only": True,
        "builder": "kernel/ui/desktop_server.build_trit_status",
        "route": "/api/trit/status",
        "mcp_tool": "trinity_trit_score",
        "source": payload.get("source"),
        "lines": lines,
        "runtimes": runtimes,
        "sea_slot_present": payload.get("sea_slot_present"),
        "hid_on_equity": False,
        "watts_measured": False,
        "payload": payload,
    }


def tritpack_receipt() -> Dict[str, Any]:
    """Read-only Inference & TritPack Interconnect receipt: the exact payload GET /api/tritpack/status
    and the trinity_tritpack_status MCP tool return (same build_tritpack_status() builder).

    No daemon, no HID, no equity path, no model pull, no writes inside repo.
    """
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from kernel.ui import desktop_server

    payload = desktop_server.build_tritpack_status()
    probe = payload.get("landsea_c_accelerator") or {}
    reg = payload.get("pin_registry") or {}
    tsf = payload.get("trit_score_filter") or {}
    return {
        "ok": bool(payload.get("ok")),
        **envelope(),
        "kind": "read_only_tritpack_receipt",
        "read_only": True,
        "builder": "kernel/ui/desktop_server.build_tritpack_status",
        "route": "/api/tritpack/status",
        "mcp_tool": "trinity_tritpack_status",
        "engine": probe.get("engine"),
        "parity_checked": bool(probe.get("parity_checked")),
        "rollout_parity_exact": bool(probe.get("rollout_parity_exact")),
        "max_dev": probe.get("max_dev"),
        "c_kernel_owner": payload.get("c_kernel_owner", "goldend"),
        "modules": reg.get("modules"),
        "sea_slot_present": reg.get("sea_slot_present"),
        "slot26_present": reg.get("slot26_present"),
        "land_close": (tsf.get("land") or {}).get("close"),
        "sea_close": (tsf.get("sea") or {}).get("close"),
        "hid_on_equity": False,
        "watts_measured": False,
        "payload": payload,
    }


def horizon_pack80_receipt() -> Dict[str, Any]:
    """Read-only Pack 80 horizon trit-pack receipt (same payload as GET /api/trit/horizon and trinity_horizon_pack80_status)."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from kernel.bench import horizon_trit_math

    payload = horizon_trit_math.pack80_status()
    return {
        "ok": bool(payload.get("ok")),
        **envelope(),
        "kind": "read_only_horizon_pack80_receipt",
        "read_only": True,
        "builder": "kernel/bench/horizon_trit_math.pack80_status",
        "route": "/api/trit/horizon",
        "mcp_tool": "trinity_horizon_pack80_status",
        "close": payload.get("close"),
        "watts_measured": False,
        "model_pull": False,
        "payload": payload,
    }


def horizon_pack84_receipt() -> Dict[str, Any]:
    """Read-only Pack 81-84 continuation receipt (same payload as GET /api/trit/pack84 and trinity_pack84_status)."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from kernel.bench import horizon_trit_math

    payload = horizon_trit_math.pack84_status()
    return {
        "ok": bool(payload.get("ok")),
        **envelope(),
        "kind": "read_only_horizon_pack84_receipt",
        "read_only": True,
        "builder": "kernel/bench/horizon_trit_math.pack84_status",
        "route": "/api/trit/pack84",
        "mcp_tool": "trinity_pack84_status",
        "close": payload.get("close"),
        "manifest_close": (payload.get("pack84_manifest") or {}).get("close"),
        "watts_measured": False,
        "model_pull": False,
        "payload": payload,
    }


def tritpack_hardware_layer_receipt(force_l0: bool = False) -> Dict[str, Any]:
    """Read-only full-stack x hardware layer receipt (same payload as GET /api/tritpack/hardware-layer and trinity_hardware_layer_status)."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from kernel.ui import juniorhome_tritpack_wrapper

    payload = juniorhome_tritpack_wrapper.build_integrated_tritpack_status(force_l0=force_l0)
    return {
        "ok": bool(payload.get("ok")),
        **envelope(),
        "kind": "read_only_tritpack_hardware_layer_receipt",
        "read_only": True,
        "builder": "kernel/ui/juniorhome_tritpack_wrapper.build_integrated_tritpack_status",
        "route": "/api/tritpack/hardware-layer",
        "mcp_tool": "trinity_hardware_layer_status",
        "active_layer": (payload.get("compute_layer") or {}).get("active_layer"),
        "userspace_only": True,
        "bios_kernel_boot": False,
        "bios_kernel_v00_ready": False,
        "close": payload.get("close"),
        "watts_measured": False,
        "model_pull": False,
        "payload": payload,
    }


def pin_registry_rail_receipt() -> Dict[str, Any]:
    """Read-only pin-registry control receipt: Engine Rail #15, 6-runtime harness, Pack 87 base243 (same payload as trinity_pin_registry_status and GET /api/harness/rails source)."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from kernel.engines import pin_registry_rail

    payload = pin_registry_rail.build_pin_registry_control_status()
    return {
        "ok": bool(payload.get("ok")),
        **envelope(),
        "kind": "read_only_pin_registry_rail_receipt",
        "read_only": True,
        "builder": "kernel/engines/pin_registry_rail.build_pin_registry_control_status",
        "route": "/api/harness/rails",
        "mcp_tool": "trinity_pin_registry_status",
        "pack87_close": (payload.get("pack87") or {}).get("pinned_close"),
        "pack93_close": (payload.get("pack93") or {}).get("pinned_close"),
        "stars_phase1_ok": (payload.get("stars_phase1") or {}).get("ok"),
        "stars_phase1_close": (payload.get("stars_phase1") or {}).get("close"),
        "base243_roundtrip_exact": ((payload.get("pack87") or {}).get("base243_roundtrip") or {}).get("roundtrip_exact"),
        "userspace_only": True,
        "bios_kernel_boot": False,
        "bios_kernel_v00_ready": False,
        "close": payload.get("close"),
        "watts_measured": False,
        "model_pull": False,
        "payload": payload,
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="JuniorHome continuous local telemetry rail (127.0.0.1 only)")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--trit-score", action="store_true",
                    help="print the read-only trit score receipt (same payload as GET /api/trit/status)")
    ap.add_argument("--tritpack", action="store_true",
                    help="print the read-only Inference & TritPack receipt (same payload as GET /api/tritpack/status)")
    ap.add_argument("--horizon-pack80", action="store_true",
                    help="print the read-only Pack 80 horizon trit-pack receipt (same payload as GET /api/trit/horizon)")
    ap.add_argument("--horizon-pack84", action="store_true",
                    help="print the read-only Pack 81-84 continuation receipt (same payload as GET /api/trit/pack84)")
    ap.add_argument("--tritpack-hardware-layer", action="store_true",
                    help="print the read-only full-stack x hardware layer receipt (same payload as GET /api/tritpack/hardware-layer)")
    ap.add_argument("--pin-registry-rail", action="store_true",
                    help="print the read-only pin-registry control receipt (Engine Rail #15, 6-runtime harness, Pack 87 base243)")
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--host", default=BIND_HOST)
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--interval", type=float, default=5.0)
    ap.add_argument("--alerts-jsonl", default=None)
    ap.add_argument("--ledger-jsonl", default=None)
    args = ap.parse_args(argv)
    if args.trit_score:
        print(json.dumps(trit_score_receipt(), indent=1, sort_keys=True))
        return 0
    if args.tritpack:
        print(json.dumps(tritpack_receipt(), indent=1, sort_keys=True))
        return 0
    if args.horizon_pack80:
        print(json.dumps(horizon_pack80_receipt(), indent=1, sort_keys=True))
        return 0
    if args.horizon_pack84:
        print(json.dumps(horizon_pack84_receipt(), indent=1, sort_keys=True))
        return 0
    if args.tritpack_hardware_layer:
        print(json.dumps(tritpack_hardware_layer_receipt(), indent=1, sort_keys=True))
        return 0
    if args.pin_registry_rail:
        receipt = pin_registry_rail_receipt()
        print(json.dumps(receipt, indent=1, sort_keys=True))
        return 0 if receipt["ok"] else 1
    if args.selftest:
        res = run_selftest()
        print(json.dumps(res, indent=1, sort_keys=True))
        return 0 if res["ok"] else 1
    eng = TelemetryEngine(interval=args.interval, history_path=args.alerts_jsonl,
                          ledger_path=args.ledger_jsonl)
    if args.once or not args.serve:
        print(json.dumps(eng.sample_once(), indent=1, sort_keys=True))
        return 0
    try:
        require_loopback(args.host)
    except ValueError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 2
    server = serve(eng, host=args.host, port=args.port)
    eng.start()
    print(json.dumps({**envelope(), "service": "telemetry_rail",
                      "port": server.server_address[1], "interval": eng.interval}))
    sys.stdout.flush()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        eng.stop()
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
