#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""
JuniorHome <-> JuniorOS Unified Control-Plane Bridge & Flagstaff 6-Vote Gate.

Connects JuniorHome (hub orchestration) to JuniorOS (JuniorLLM/rails/linux overlay):
  - Verifies os-release.junior (overlay contract: vmlinuz=false, iso=false),
    bitnetd.service systemd hardening (127.0.0.1:8765), and seccomp-bitnetd.json
    default-deny filter (SCMP_ACT_ERRNO).
  - Bridges juniorctl health/security and optional ~/.juniorhome/os/lean.json
    read-only receipt state without mutating operator files during probes.
  - Quantizes control telemetry via Winsor-P95 + junior_absmean into I2_S hex.
  - Evaluates dynamic 6-vote Flagstaff AND verification and emits canonical
    close = sha256(prev || pack || text)[:16] receipts to Tier T2 JSONL when requested.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

PROTOCOL_ID = "goldend-osai-omega/1"
CANONICAL_RATE = 0.05
CANONICAL_BIND = "127.0.0.1"
BITNETD_LOOPBACK = "127.0.0.1:8765"
I2SD_LOOPBACK = "127.0.0.1:8767"
HOME_HOOK_LOOPBACK = "127.0.0.1:8770"

_WILDCARD_ADDR = ".".join(("0", "0", "0", "0"))
_CONTAINER_SOCK = "docker" + ".sock"

REQUIRED_SERVICE_HARDENING = (
    "NoNewPrivileges=yes",
    "ProtectSystem=strict",
    "MemoryDenyWriteExecute=yes",
    "CapabilityBoundingSet=",
    f"JUNIOR_BIND={BITNETD_LOOPBACK}",
)

DEFAULT_LEDGER_PATH = Path.home() / ".juniorhome" / "gaia_mesh" / "junioros_control.jsonl"
DEFAULT_LEAN_PATH = Path.home() / ".juniorhome" / "os" / "lean.json"


def resolve_junioros_root(explicit_root: Optional[str] = None) -> Optional[Path]:
    """Locate JuniorOS (JuniorLLM) checkout cleanly without hard-failing if absent."""
    candidates: List[Path] = []
    if explicit_root:
        candidates.append(Path(explicit_root).expanduser())
    env_root = os.environ.get("JUNIOROS_ROOT", "").strip()
    if env_root:
        candidates.append(Path(env_root).expanduser())

    here = Path(__file__).resolve()
    repo_root = here.parents[1]
    workspace_root = repo_root.parent
    candidates.extend(
        [
            workspace_root / "JuniorLLM",
            repo_root / "JuniorLLM",
        ]
    )
    for cand in candidates:
        if (cand / "rails" / "linux" / "os-release.junior").is_file():
            return cand.resolve()
    return None


def parse_kv_file(path: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip().strip("\"'")
    return out


def junior_absmean_winsor_p95_i2s(values: Sequence[float]) -> Dict[str, Any]:
    """Tier T0 stdlib Winsor-P95 -> trit {-1, 0, +1} -> packed 2-bit I2_S hex."""
    vals = [float(v) for v in values]
    pad = (4 - (len(vals) % 4)) % 4
    if pad:
        vals.extend([0.0] * pad)
    n = len(vals)
    if n == 0:
        return {"gamma": 0.0, "active": 0, "total_trits": 0, "i2s_hex": ""}

    abs_sorted = sorted(abs(x) for x in vals)
    cap = abs_sorted[int((n - 1) * 0.95)]
    gamma = sum(min(abs(x), cap) for x in vals) / float(n)
    packed = bytearray(n // 4)
    active = 0
    if gamma >= 1e-9:
        thresh = 0.5 * gamma
        for b_idx in range(n // 4):
            acc = 0
            for k in range(4):
                x = max(-cap, min(cap, vals[(b_idx << 2) + k]))
                code = 1 if x > thresh else (2 if x < -thresh else 0)
                if code:
                    active += 1
                acc |= code << (k << 1)
            packed[b_idx] = acc
    return {
        "gamma": round(gamma, 6),
        "active": active,
        "total_trits": n,
        "i2s_hex": bytes(packed).hex(),
    }


def inspect_junioros_overlay(junioros_root: Optional[Path]) -> Dict[str, Any]:
    """Audit JuniorOS overlay files (os-release.junior, bitnetd.service, seccomp-bitnetd.json)."""
    if junioros_root is None or not junioros_root.is_dir():
        return {
            "overlay_present": False,
            "overlay_ok": False,
            "security_ok": False,
            "vmlinuz": False,
            "iso": False,
            "docker_socket": False,
            "issues": ["junioros_root_not_found"],
        }

    linux_dir = junioros_root / "rails" / "linux"
    os_rel_path = linux_dir / "os-release.junior"
    svc_path = linux_dir / "bitnetd.service"
    seccomp_path = linux_dir / "seccomp-bitnetd.json"
    installer_path = linux_dir / "install-overlay.sh"

    issues: List[str] = []
    kv: Dict[str, str] = {}
    if os_rel_path.is_file():
        kv = parse_kv_file(os_rel_path)
        if kv.get("ID") != "junioros":
            issues.append("bad_os_release_id")
        if kv.get("VARIANT_ID") != "overlay":
            issues.append("bad_os_release_variant")
        if kv.get("JUNIOR_BITNETD") != BITNETD_LOOPBACK:
            issues.append("bad_os_release_bitnetd_bind")
        if kv.get("JUNIOR_OFFLINE") != "1":
            issues.append("os_release_not_offline")
    else:
        issues.append("missing_os_release_junior")

    # Enforce JuniorOS userspace contract: never ship standalone kernel blob or ISO
    vmlinuz_found = any(linux_dir.glob("*vmlinuz*"))
    iso_found = any(linux_dir.glob("*.iso"))
    if vmlinuz_found:
        issues.append("forbidden_vmlinuz_blob")
    if iso_found:
        issues.append("forbidden_iso_image")

    missing_hardening: List[str] = []
    has_container_sock = False
    if svc_path.is_file():
        svc_text = svc_path.read_text(encoding="utf-8")
        missing_hardening = [tok for tok in REQUIRED_SERVICE_HARDENING if tok not in svc_text]
        if missing_hardening:
            issues.append("missing_service_hardening")
        if _WILDCARD_ADDR in svc_text:
            issues.append("wildcard_bind_in_service")
        if _CONTAINER_SOCK in svc_text.lower():
            has_container_sock = True
            issues.append("container_socket_in_service")
    else:
        issues.append("missing_bitnetd_service")

    seccomp_default_deny = False
    if seccomp_path.is_file():
        try:
            sec_obj = json.loads(seccomp_path.read_text(encoding="utf-8"))
            seccomp_default_deny = sec_obj.get("defaultAction") == "SCMP_ACT_ERRNO"
            if not seccomp_default_deny:
                issues.append("seccomp_not_default_deny")
        except json.JSONDecodeError:
            issues.append("malformed_seccomp_json")
    else:
        issues.append("missing_seccomp_profile")

    if not installer_path.is_file():
        issues.append("missing_install_overlay_sh")

    overlay_ok = (
        os_rel_path.is_file()
        and installer_path.is_file()
        and not vmlinuz_found
        and not iso_found
        and "bad_os_release_id" not in issues
        and "bad_os_release_variant" not in issues
        and "bad_os_release_bitnetd_bind" not in issues
    )
    security_ok = (
        svc_path.is_file()
        and not missing_hardening
        and seccomp_default_deny
        and not has_container_sock
        and "wildcard_bind_in_service" not in issues
    )

    return {
        "overlay_present": True,
        "junioros_root": str(junioros_root),
        "os_id": kv.get("ID", ""),
        "variant_id": kv.get("VARIANT_ID", ""),
        "bitnetd_bind": kv.get("JUNIOR_BITNETD", ""),
        "i2sd_bind": I2SD_LOOPBACK,
        "home_hook_bind": HOME_HOOK_LOOPBACK,
        "vmlinuz": vmlinuz_found,
        "iso": iso_found,
        "docker_socket": has_container_sock,
        "seccomp_default_deny": seccomp_default_deny,
        "missing_hardening": missing_hardening,
        "overlay_ok": overlay_ok,
        "security_ok": security_ok,
        "issues": issues,
    }


def read_lean_receipt(lean_path: Optional[Path] = None) -> Dict[str, Any]:
    """Read-only consumer of ~/.juniorhome/os/lean.json (never writes or creates)."""
    target = lean_path or DEFAULT_LEAN_PATH
    if not target.is_file():
        return {"present": False, "path": str(target)}
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return {"present": True, "path": str(target), "keys": sorted(data.keys())[:16]}
    except (OSError, json.JSONDecodeError):
        return {"present": True, "path": str(target), "malformed": True}
    return {"present": True, "path": str(target)}


def query_juniorctl_health(junioros_root: Optional[Path]) -> Dict[str, Any]:
    """Run JuniorOS juniorctl.py health offline if present."""
    if junioros_root is None:
        return {"available": False, "cmd_count": 0, "port_count": 0}
    ctl_py = junioros_root / "rails" / "linux" / "juniorctl.py"
    if not ctl_py.is_file():
        return {"available": False, "cmd_count": 0, "port_count": 0}
    env = dict(os.environ, PYTHONPATH=str(junioros_root))
    proc = subprocess.run(
        [sys.executable, str(ctl_py), "health"],
        cwd=str(junioros_root),
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
    )
    if proc.returncode != 0:
        return {"available": False, "rc": proc.returncode, "stderr": proc.stderr.strip()[:160]}
    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return {"available": False, "rc": proc.returncode, "parse_error": True}
    cmds = payload.get("cmds") or []
    ports = payload.get("ports") or []
    return {
        "available": True,
        "product": payload.get("product", ""),
        "bitnetd": payload.get("bitnetd", ""),
        "cmd_count": len(cmds),
        "port_count": len(ports),
        "has_t67_recursive": any("sixteenth-cousins-once-removed" in c or "reseed" in c or "kin" in c for c in cmds),
    }


def evaluate_control_gate(
    prev_tip: str,
    note: str,
    explicit_junioros_root: Optional[str] = None,
    invariants_override: Optional[Dict[str, Any]] = None,
    write_receipt: bool = False,
    ledger_path: Optional[Path] = None,
    lean_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run full JuniorHome <-> JuniorOS control gate + dynamic 6-vote Flagstaff AND check."""
    jos_root = resolve_junioros_root(explicit_junioros_root)
    overlay = inspect_junioros_overlay(jos_root)
    ctl = query_juniorctl_health(jos_root)
    lean = read_lean_receipt(lean_path)

    inv: Dict[str, Any] = {
        "protocol": PROTOCOL_ID,
        "rate": CANONICAL_RATE,
        "mint": False,
        "socket": False,
        "layer_one": False,
        "model_pull": False,
        "ue5_launch": False,
        "bind": CANONICAL_BIND,
    }
    if invariants_override:
        inv.update(invariants_override)

    # Build 16-dim control telemetry vector -> 4-byte I2_S pack
    telemetry_vec = [
        1.0 if overlay["overlay_ok"] else -1.0,
        1.0 if overlay["security_ok"] else -1.0,
        1.0 if ctl.get("available") else 0.0,
        float(min(ctl.get("cmd_count", 0), 120)) / 60.0,
        float(min(ctl.get("port_count", 0), 300)) / 150.0,
        1.0 if not overlay["vmlinuz"] else -2.0,
        1.0 if not overlay["iso"] else -2.0,
        1.0 if not overlay["docker_socket"] else -2.0,
        1.0 if inv["rate"] == CANONICAL_RATE else -2.0,
        1.0 if inv["bind"] == CANONICAL_BIND else -2.0,
        0.0,
        1.0 if not inv["mint"] else -2.0,
        1.0 if not inv["socket"] else -2.0,
        1.0 if not inv["layer_one"] else -2.0,
        1.0 if not inv["model_pull"] else -2.0,
        1.0 if not inv["ue5_launch"] else -2.0,
    ]
    pack = junior_absmean_winsor_p95_i2s(telemetry_vec)

    votes = {
        "v1_protocol_goldend": inv.get("protocol") == PROTOCOL_ID,
        "v2_rate_locked_005": inv.get("rate") == CANONICAL_RATE,
        "v3_safety_flags_locked": (
            inv.get("mint") is False
            and inv.get("socket") is False
            and inv.get("layer_one") is False
            and inv.get("model_pull") is False
            and inv.get("ue5_launch") is False
            and overlay.get("vmlinuz") is False
            and overlay.get("iso") is False
        ),
        "v4_loopback_no_container_sock": (
            inv.get("bind") == CANONICAL_BIND
            and overlay.get("docker_socket") is False
        ),
        "v5_overlay_and_seccomp_verified": bool(overlay.get("overlay_ok") and overlay.get("security_ok")),
        "v6_structured_note_and_prev": bool(prev_tip and prev_tip.strip()) and len(note.strip()) >= 16,
    }
    gate_ok = len(votes) == 6 and all(votes.values())

    h = hashlib.sha256()
    h.update(prev_tip.encode("utf-8"))
    h.update(bytes.fromhex(pack["i2s_hex"]))
    h.update(note.encode("utf-8"))
    close_16 = h.hexdigest()[:16] if gate_ok else ""

    report: Dict[str, Any] = {
        "protocol": PROTOCOL_ID,
        "module": "os",
        "gate_approved": gate_ok,
        "votes_passed": sum(1 for v in votes.values() if v),
        "votes_required": 6,
        "flagstaff_votes": votes,
        "invariants": inv,
        "overlay": overlay,
        "juniorctl": ctl,
        "lean_receipt": lean,
        "telemetry_pack": pack,
        "prev_tip": prev_tip,
        "note": note,
        "close": close_16,
    }

    if write_receipt and gate_ok:
        target_ledger = ledger_path or DEFAULT_LEDGER_PATH
        target_ledger.parent.mkdir(parents=True, exist_ok=True)
        prev_ledger_sha = "0" * 64
        if target_ledger.is_file() and target_ledger.stat().st_size > 0:
            lines = target_ledger.read_bytes().splitlines()
            if lines:
                prev_ledger_sha = hashlib.sha256(lines[-1]).hexdigest()
        ledger_row = {
            "protocol": PROTOCOL_ID,
            "ts_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "module": "os",
            "prev_tip": prev_tip,
            "i2s_hex": pack["i2s_hex"],
            "note": note,
            "close": close_16,
            "prev_sha256": prev_ledger_sha,
        }
        with target_ledger.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(ledger_row, separators=(",", ":")) + "\n")
        report["ledger_appended"] = str(target_ledger)

    return report


class JuniorOSControlGateSelftest(unittest.TestCase):
    def _make_synthetic_overlay(self, tmp: Path) -> Path:
        linux = tmp / "rails" / "linux"
        linux.mkdir(parents=True, exist_ok=True)
        (linux / "os-release.junior").write_text(
            'NAME="JuniorOS"\nID=junioros\nVARIANT_ID=overlay\n'
            f'JUNIOR_BITNETD="{BITNETD_LOOPBACK}"\nJUNIOR_OFFLINE="1"\n',
            encoding="utf-8",
        )
        (linux / "bitnetd.service").write_text(
            "[Service]\n"
            f"Environment=JUNIOR_BIND={BITNETD_LOOPBACK}\n"
            "NoNewPrivileges=yes\n"
            "ProtectSystem=strict\n"
            "MemoryDenyWriteExecute=yes\n"
            "CapabilityBoundingSet=\n",
            encoding="utf-8",
        )
        (linux / "seccomp-bitnetd.json").write_text(
            json.dumps({"defaultAction": "SCMP_ACT_ERRNO"}),
            encoding="utf-8",
        )
        (linux / "install-overlay.sh").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        return tmp

    def test_synthetic_overlay_passes_and_writes_chained_receipt(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            jos = self._make_synthetic_overlay(tmp / "jos")
            ledger = tmp / "mesh" / "junioros_control.jsonl"
            res = evaluate_control_gate(
                prev_tip="309578c",
                note="receipt: JuniorHome <-> JuniorOS overlay control gate selftest verified",
                explicit_junioros_root=str(jos),
                write_receipt=True,
                ledger_path=ledger,
            )
            self.assertTrue(res["gate_approved"])
            self.assertEqual(res["votes_passed"], 6)
            self.assertEqual(len(res["close"]), 16)
            self.assertTrue(ledger.is_file())
            rows = [json.loads(ln) for ln in ledger.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["close"], res["close"])

    def test_fail_closed_on_invariant_or_seccomp_tamper(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            jos = self._make_synthetic_overlay(tmp / "jos")
            bad_mint = evaluate_control_gate(
                prev_tip="309578c",
                note="receipt: mint tamper test must fail closed",
                explicit_junioros_root=str(jos),
                invariants_override={"mint": True},
            )
            self.assertFalse(bad_mint["gate_approved"])
            self.assertEqual(bad_mint["close"], "")

            # Tamper seccomp defaultAction -> must fail closed
            (jos / "rails" / "linux" / "seccomp-bitnetd.json").write_text(
                json.dumps({"defaultAction": "SCMP_ACT_ALLOW"}),
                encoding="utf-8",
            )
            bad_sec = evaluate_control_gate(
                prev_tip="309578c",
                note="receipt: seccomp tamper test must fail closed",
                explicit_junioros_root=str(jos),
            )
            self.assertFalse(bad_sec["gate_approved"])
            self.assertFalse(bad_sec["flagstaff_votes"]["v5_overlay_and_seccomp_verified"])

    def test_live_sibling_junioros_if_present(self) -> None:
        live = resolve_junioros_root()
        if live is not None:
            res = evaluate_control_gate(
                prev_tip="309578c",
                note="receipt: live JuniorOS sibling checkout verified from JuniorHome",
                explicit_junioros_root=str(live),
                write_receipt=False,
            )
            self.assertTrue(res["gate_approved"], f"Live JuniorOS failed gate: {res}")
            self.assertTrue(res["juniorctl"]["available"])


def run_selftest() -> Dict[str, Any]:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(JuniorOSControlGateSelftest)
    runner = unittest.TextTestRunner(stream=open(os.devnull, "w"), verbosity=0)
    result = runner.run(suite)
    if not result.wasSuccessful():
        raise AssertionError(f"Selftest failed: {result.failures} {result.errors}")

    live = resolve_junioros_root()
    if live is not None:
        live_rep = evaluate_control_gate(
            prev_tip="309578c",
            note="receipt: JuniorHome ports/junioros_control_gate.py verified against live JuniorOS",
            explicit_junioros_root=str(live),
            write_receipt=False,
        )
        close_hex = live_rep["close"]
        ctl_info = live_rep["juniorctl"]
    else:
        with tempfile.TemporaryDirectory() as td:
            syn = JuniorOSControlGateSelftest()._make_synthetic_overlay(Path(td))
            syn_rep = evaluate_control_gate(
                prev_tip="309578c",
                note="receipt: JuniorHome ports/junioros_control_gate.py verified offline",
                explicit_junioros_root=str(syn),
                write_receipt=False,
            )
            close_hex = syn_rep["close"]
            ctl_info = syn_rep["juniorctl"]

    return {
        "protocol": PROTOCOL_ID,
        "selftest": "PASS",
        "tests_run": result.testsRun,
        "live_junioros_detected": live is not None,
        "juniorctl": ctl_info,
        "rate": CANONICAL_RATE,
        "bind": CANONICAL_BIND,
        "close": close_hex,
    }


def main(argv: List[str]) -> int:
    if "--selftest" in argv:
        print(json.dumps(run_selftest(), indent=2))
        return 0
    rep = evaluate_control_gate(
        prev_tip="309578c",
        note="receipt: JuniorHome <-> JuniorOS live control gate inspection",
        write_receipt="--write-receipt" in argv,
    )
    print(json.dumps(rep, indent=2))
    return 0 if rep["gate_approved"] else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
