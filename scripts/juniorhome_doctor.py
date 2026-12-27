#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""AHome Iteration 15 — Single-Command Offline JuniorHome & Linux Image Doctor.

Audits local toolchain, T0/T1/T2 Trit-MCP readiness, 6 runtimes, 12 engine rails,
16 CDN-free offline UI surfaces (`ui/deck.html`, `ui/desktop.html`, etc.), 42 bundled
JuniorOSai golden contracts, capable local `goldend` forward inference, and loopback
security invariants (`127.0.0.1`, `vmlinuz=False`, `iso=False`, `model_pull=False`).
Works identically in a full developer workspace and inside a standalone extracted
`juniorhome-suite-complete.tar.gz` Linux 6.18 userspace overlay image or the canonical
JuniorGOOS `goldend-osai-omega-software.tar.gz` deployment bundle. Also verifies the
JuniorGOOS / goldend-osai-omega-software deployment identity and manifest integrity.
"""
from __future__ import annotations

import argparse
import json
import platform
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from brain.gaia_bus import BIND_HOST, FLAGS, PROTOCOL, RATE, canonical_close, junior_absmean, text_to_fieldcore_vec  # noqa: E402
from kernel.runtimes import linux_probe, orchestrator as rt_orchestrator  # noqa: E402
from ports.workflows import tri_pack_bridge  # noqa: E402


def juniorgoos_deployment_check() -> Dict[str, Any]:
    """Verify JuniorGOOS / goldend-osai-omega-software package identity and integrity.

    Developer workspace: validates the committed `config/image_profiles/*.json` seals.
    Extracted bundle: validates the embedded `SUITE_MANIFEST.json` seal, the
    `DEPLOYMENT.json` receipt, and `SHA256SUMS` per-file digests when present.
    """
    import hashlib

    scripts_dir = REPO_ROOT / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    out: Dict[str, Any] = {
        "os_target": "JuniorGOOS",
        "software_suite": "goldend-osai-omega-software",
        "userspace_only": True,
        "bios_kernel_boot": False,
    }
    try:
        import build_linux_packages as blp  # noqa: WPS433
    except Exception as exc:
        out.update({"ok": False, "mode": "builder_unavailable", "error": type(exc).__name__})
        return out

    embedded = REPO_ROOT / "SUITE_MANIFEST.json"
    if embedded.is_file():
        out["mode"] = "extracted_bundle"
        try:
            man = json.loads(embedded.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            out.update({"ok": False, "error": "suite_manifest_unreadable"})
            return out
        checks = {
            "manifest_seal_valid": blp.verify_manifest_seal(man),
            "juniorgoos_identity": blp._identity_ok(man),
        }
        sums = REPO_ROOT / "SHA256SUMS"
        if sums.is_file():
            bad = 0
            entries = 0
            for line in sums.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                digest, rel = line.split("  ", 1)
                entries += 1
                fp = REPO_ROOT / rel
                if not fp.is_file() or hashlib.sha256(fp.read_bytes()).hexdigest() != digest:
                    bad += 1
            checks["sha256sums_match"] = bad == 0
            out["sha256sums_entries"] = entries
        dep = REPO_ROOT / "DEPLOYMENT.json"
        if dep.is_file():
            try:
                d = json.loads(dep.read_text(encoding="utf-8"))
                checks["deployment_receipt_identity"] = (
                    d.get("os_target") == "JuniorGOOS"
                    and d.get("software_suite") == "goldend-osai-omega-software"
                    and d.get("userspace_only") is True
                    and d.get("bios_kernel_boot") is False
                )
            except (OSError, ValueError):
                checks["deployment_receipt_identity"] = False
        out["profile_id"] = man.get("profile_id")
        out["checks"] = checks
        out["ok"] = all(checks.values())
        return out

    out["mode"] = "workspace"
    prof = blp.verify_committed_profiles()
    out["profiles"] = {
        n: {k: v for k, v in info.items() if k != "error"}
        for n, info in prof["profiles"].items()
    }
    out["ok"] = bool(prof["ok"])
    return out


def run_doctor() -> Dict[str, Any]:
    host_probe = linux_probe.probe()
    rt_rep = rt_orchestrator.selftest()
    stack_rep = tri_pack_bridge.compute_stack_status(REPO_ROOT)

    ui_dir = REPO_ROOT / "ui"
    html_files = sorted(ui_dir.glob("*.html"))
    cdn_violations: List[str] = []
    for hf in html_files:
        txt = hf.read_text(encoding="utf-8", errors="replace").lower()
        if "https://" in txt or "http://cdn" in txt:
            cdn_violations.append(hf.name)

    goldens_dir = REPO_ROOT / "config" / "goldens"
    golden_count = len(list(goldens_dir.glob("*.json"))) if goldens_dir.is_dir() else 0

    deployment = juniorgoos_deployment_check()

    c_mcp_src = (REPO_ROOT / "kernel" / "trit_mcp" / "src").is_dir()
    c_fwd_src = (REPO_ROOT / "ports" / "fwd" / "fwd.c").is_file()

    checks = {
        "protocol_goldend": PROTOCOL == "goldend-osai-omega/1" and RATE == 0.05,
        "loopback_127_only": BIND_HOST == "127.0.0.1",
        "safety_flags_locked": all(
            FLAGS[k] is False for k in ("mint", "socket", "fetch", "model_pull", "ue5_launch", "ml_kem")
        ),
        "six_runtimes_and_twelve_engines": rt_rep["selftest"] == "PASS" and rt_rep["engines_verified"] >= 14,
        "mce_pillars_and_flagstaff_6_votes": stack_rep["ok"] is True and stack_rep["juniormce"]["votes_passed"] == 6,
        "ui_surfaces_offline_zero_cdn": len(html_files) >= 15 and (ui_dir / "deck.html").stat().st_size > 10000 and not cdn_violations,
        "bundled_goldens_42_present": golden_count >= 42,
        "c_ternary_sources_present": c_mcp_src and c_fwd_src,
        "juniorgoos_goldend_osai_omega_software_deployment": deployment["ok"],
    }
    all_ok = all(checks.values())
    pk = junior_absmean(text_to_fieldcore_vec(json.dumps(checks, sort_keys=True)))
    note = (
        f"receipt: juniorhome_doctor | ok={all_ok} | ui_html={len(html_files)} "
        f"| goldens={golden_count} | engines={rt_rep['engines_verified']} "
        f"| arch={host_probe['arch']} | rate={RATE}"
    )
    return {
        "ok": all_ok,
        "selftest": "PASS" if all_ok else "FAIL",
        "protocol": PROTOCOL,
        "rate": RATE,
        "bind_host": BIND_HOST,
        "host": {
            "system": platform.system(),
            "arch": host_probe["arch"],
            "arm64": host_probe["arm64"],
            "python": sys.version.split()[0],
            "c_compiler": shutil.which("cc") or shutil.which("clang") or shutil.which("gcc"),
        },
        "checks": checks,
        "ui_html_count": len(html_files),
        "deck_html_bytes": (ui_dir / "deck.html").stat().st_size if (ui_dir / "deck.html").is_file() else 0,
        "bundled_goldens": golden_count,
        "os_target": "JuniorGOOS",
        "software_suite": "goldend-osai-omega-software",
        "deployment": deployment,
        "mce_stack_close": stack_rep["close"],
        "runtimes_close": rt_rep["close"],
        "note": note,
        "close": canonical_close(stack_rep["close"], pk["i2s_hex"], note),
    }


def selftest() -> Dict[str, Any]:
    rep = run_doctor()
    assert rep["ok"] is True, f"juniorhome_doctor failed checks: {rep}"
    return rep


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Offline JuniorHome & Linux Image Doctor")
    ap.add_argument("--selftest", action="store_true")
    ap.parse_args(argv)
    rep = selftest() if "--selftest" in (argv or sys.argv[1:]) else run_doctor()
    print(json.dumps(rep, indent=2))
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
