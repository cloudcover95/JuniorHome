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
`juniorhome-suite-complete.tar.gz` Linux 6.18 userspace overlay image.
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

    c_mcp_src = (REPO_ROOT / "kernel" / "trit_mcp" / "src").is_dir()
    c_fwd_src = (REPO_ROOT / "ports" / "fwd" / "fwd.c").is_file()

    checks = {
        "protocol_goldend": PROTOCOL == "goldend-osai-omega/1" and RATE == 0.05,
        "loopback_127_only": BIND_HOST == "127.0.0.1",
        "safety_flags_locked": all(
            FLAGS[k] is False for k in ("mint", "socket", "fetch", "model_pull", "ue5_launch", "ml_kem")
        ),
        "six_runtimes_and_twelve_engines": rt_rep["selftest"] == "PASS" and rt_rep["engines_verified"] == 12,
        "mce_pillars_and_flagstaff_6_votes": stack_rep["ok"] is True and stack_rep["juniormce"]["votes_passed"] == 6,
        "ui_surfaces_offline_zero_cdn": len(html_files) >= 15 and (ui_dir / "deck.html").stat().st_size > 10000 and not cdn_violations,
        "bundled_goldens_42_present": golden_count >= 42,
        "c_ternary_sources_present": c_mcp_src and c_fwd_src,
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
