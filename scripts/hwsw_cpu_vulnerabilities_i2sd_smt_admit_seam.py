#!/usr/bin/env python3
"""Hardware-to-software seam emulator: /sys/devices/system/cpu/vulnerabilities/* -> i2sd mitigation admit.

Roadmap item
  JuniorHome docs/ROADMAP.md item 3, "i2sd userspace -- 127.0.0.1:8767. No
  docker.sock." The seam decides, from the CPU vulnerability reports alone,
  whether the i2sd userspace daemon may run at full tile width ("full"),
  must run with SMT-sibling sharing off ("single_thread"), or must hold.
  SBC (JuniorOS T4, often ARM with spectre-v2 only) and SFF (JuniorHome T0,
  x86 with the full file set) are both covered. Not ROADMAP T13 (overnight
  owns it). Not item 5 (ue5_launch stays False).

What it emulates
  In-memory fixtures shaped like the one-line files under
  /sys/devices/system/cpu/vulnerabilities/ (spectre_v1, spectre_v2, meltdown,
  mds, l1tf, retbleed, srbds, mmio_stale_data, spec_store_bypass) plus the
  smt/control string ("on", "off", "forceoff", "notsupported"). Each line is
  classed by its prefix: "Not affected" -> ok, "Mitigation: ..." -> mitigated,
  "Vulnerable" (including "Vulnerable: ..." and "Vulnerable; SMT ...") ->
  vulnerable, anything else or a missing file -> unknown. Rules, in order:
  1. Bind: the i2sd bind string must be exactly 127.0.0.1:8767, else reject.
  2. Any vulnerable class on meltdown, spectre_v2 or retbleed -> "hold"
     (i2sd keeps per-request keys and receipts in process memory).
  3. Any other vulnerable class -> "hold" on SFF; on SBC -> "single_thread"
     with flag vuln_accepted_sbc (SBC runs one trusted tenant).
  4. Any mitigated line that mentions "SMT vulnerable" or "SMT mitigated is
     not" and smt is "on" -> "single_thread" with flag smt_exposed.
  5. All present classes ok or mitigated; at least one file present ->
     "full". Missing directory entirely -> "hold" on SFF, "single_thread"
     on SBC with flag vuln_dir_absent (older vendor kernels).
  6. Unknown classes alone add a flag unknown_<name> but never raise the
     decision above single_thread.
  Each row packs its decision and three check states as real 2-bit trit
  codes (0/1/2, four per byte, I2_S order: first code in the low bits), and
  rows are chained with close rule sha256(prev || pack || text)[:16] at
  rate 0.05.

What it does not touch
  No real /sys reads, no cpuid, no MSR access, no sysctl or boot parameter
  writes, no mitigations= changes, no sockets (binds are strings; nothing
  listens or connects), no device opened, no model pull, no GGUF, no network
  fetch, no subprocess. It does not import or re-run any team file or any
  earlier hwsw_* seam. Rows go to a tempfile removed after the run; nothing
  is written under ~/.juniorhome. Flags: mint, socket, layer_one, fetch,
  ue5_launch all False. JuniorSolana and the profile repo are untouched.

How to run
  python3 scripts/hwsw_cpu_vulnerabilities_i2sd_smt_admit_seam.py        # self-test, JSON, exit 0 on pass
  python3 scripts/hwsw_cpu_vulnerabilities_i2sd_smt_admit_seam.py demo   # one line per fixture row
  Needs only Python 3.8+ stdlib.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile

RATE = 0.05
BIND = "127.0.0.1:8767"
FLAGS = {"mint": False, "socket": False, "layer_one": False, "fetch": False, "ue5_launch": False}
GENESIS = "0" * 16
DECISION_CODE = {"hold": 0, "single_thread": 1, "full": 2}
CRITICAL = ("meltdown", "spectre_v2", "retbleed")


def close(prev: str, pack: bytes, text: str) -> str:
    return hashlib.sha256(prev.encode("utf-8") + pack + text.encode("utf-8")).hexdigest()[:16]


def pack_trits(codes):
    out = bytearray()
    for i in range(0, len(codes), 4):
        b = 0
        for j, c in enumerate(codes[i:i + 4]):
            if c not in (0, 1, 2):
                raise ValueError("trit code must be 0, 1 or 2")
            b |= c << (2 * j)
        out.append(b)
    return bytes(out)


def unpack_trits(data, n):
    return [(data[i // 4] >> (2 * (i % 4))) & 3 for i in range(n)]


def classify(line):
    s = str(line or "").strip()
    if s.startswith("Not affected"):
        return "ok"
    if s.startswith("Mitigation"):
        return "mitigated"
    if s.startswith("Vulnerable"):
        return "vulnerable"
    return "unknown"


def decide(fx):
    """Return (decision, flags list, trit codes) for one fixture dict."""
    cls = fx["cls"]
    flags = []
    bind_ok = fx.get("bind") == BIND
    vulns = fx.get("vulns")
    smt = str(fx.get("smt", "notsupported")).strip()
    state = {}
    for name, line in (vulns or {}).items():
        state[name] = (classify(line), str(line))
    vuln_names = sorted(n for n, (c, _) in state.items() if c == "vulnerable")
    crit = [n for n in vuln_names if n in CRITICAL]
    smt_hit = smt == "on" and any(c == "mitigated" and ("SMT vulnerable" in t or "SMT mitigated is not" in t)
                                  for c, t in state.values())
    for n, (c, _) in sorted(state.items()):
        if c == "unknown":
            flags.append("unknown_" + n)
    vuln_state = 2
    if not bind_ok:
        dec = "hold"
        flags.insert(0, "bind_reject")
        vuln_state = 1
    elif not state:
        dec = "hold" if cls == "sff" else "single_thread"
        flags.insert(0, "vuln_dir_absent")
        vuln_state = 1
    elif crit:
        dec = "hold"
        flags.insert(0, "critical_vulnerable")
        vuln_state = 0
    elif vuln_names:
        if cls == "sff":
            dec = "hold"
            flags.insert(0, "vulnerable")
            vuln_state = 0
        else:
            dec = "single_thread"
            flags.insert(0, "vuln_accepted_sbc")
            vuln_state = 1
    elif smt_hit:
        dec = "single_thread"
        flags.insert(0, "smt_exposed")
        vuln_state = 1
    else:
        dec = "full"
    if dec == "full" and any(f.startswith("unknown_") for f in flags):
        dec = "single_thread"
        vuln_state = 1
    smt_state = 0 if smt_hit else (2 if smt in ("off", "forceoff", "notsupported") else 1)
    codes = [DECISION_CODE[dec], 2 if bind_ok else 0, vuln_state, smt_state]
    return dec, flags, codes


X86_OK = {
    "spectre_v1": "Mitigation: usercopy/swapgs barriers and __user pointer sanitization",
    "spectre_v2": "Mitigation: Enhanced / Automatic IBRS; IBPB: conditional; RSB filling",
    "meltdown": "Not affected",
    "mds": "Not affected",
    "l1tf": "Not affected",
    "retbleed": "Not affected",
    "spec_store_bypass": "Mitigation: Speculative Store Bypass disabled via prctl",
}
ARM_OK = {
    "spectre_v1": "Mitigation: __user pointer sanitization",
    "spectre_v2": "Mitigation: CSV2, BHB",
    "meltdown": "Not affected",
    "spec_store_bypass": "Not affected",
}


def _with(base, **kw):
    d = dict(base)
    d.update(kw)
    return d


FIXTURES = [
    ("sff_clean", {"cls": "sff", "bind": BIND, "smt": "on", "vulns": X86_OK}, "full", []),
    ("sbc_clean", {"cls": "sbc", "bind": BIND, "smt": "notsupported", "vulns": ARM_OK}, "full", []),
    ("sff_meltdown", {"cls": "sff", "bind": BIND, "smt": "on", "vulns": _with(X86_OK, meltdown="Vulnerable")}, "hold", ["critical_vulnerable"]),
    ("sff_retbleed", {"cls": "sff", "bind": BIND, "smt": "off", "vulns": _with(X86_OK, retbleed="Vulnerable")}, "hold", ["critical_vulnerable"]),
    ("sbc_spectre_v2_vuln", {"cls": "sbc", "bind": BIND, "smt": "notsupported", "vulns": _with(ARM_OK, spectre_v2="Vulnerable")}, "hold", ["critical_vulnerable"]),
    ("sff_mds_vuln", {"cls": "sff", "bind": BIND, "smt": "on", "vulns": _with(X86_OK, mds="Vulnerable; SMT vulnerable")}, "hold", ["vulnerable"]),
    ("sbc_ssb_vuln", {"cls": "sbc", "bind": BIND, "smt": "notsupported", "vulns": _with(ARM_OK, spec_store_bypass="Vulnerable")}, "single_thread", ["vuln_accepted_sbc"]),
    ("sff_smt_exposed", {"cls": "sff", "bind": BIND, "smt": "on", "vulns": _with(X86_OK, l1tf="Mitigation: PTE Inversion; VMX: conditional cache flushes, SMT vulnerable")}, "single_thread", ["smt_exposed"]),
    ("sff_smt_exposed_but_off", {"cls": "sff", "bind": BIND, "smt": "off", "vulns": _with(X86_OK, l1tf="Mitigation: PTE Inversion; VMX: conditional cache flushes, SMT vulnerable")}, "full", []),
    ("sff_unknown_line", {"cls": "sff", "bind": BIND, "smt": "on", "vulns": _with(X86_OK, srbds="Unknown: dependent on hypervisor status")}, "single_thread", ["unknown_srbds"]),
    ("sbc_no_dir", {"cls": "sbc", "bind": BIND, "smt": "notsupported", "vulns": None}, "single_thread", ["vuln_dir_absent"]),
    ("sff_no_dir", {"cls": "sff", "bind": BIND, "smt": "on", "vulns": {}}, "hold", ["vuln_dir_absent"]),
    ("sff_bad_bind", {"cls": "sff", "bind": "0.0.0.0:8767", "smt": "on", "vulns": X86_OK}, "hold", ["bind_reject"]),
    ("sbc_wrong_port", {"cls": "sbc", "bind": "127.0.0.1:8765", "smt": "notsupported", "vulns": ARM_OK}, "hold", ["bind_reject"]),
]


def _text(name, cls, dec, flags):
    return json.dumps({"row": name, "cls": cls, "decision": dec, "flags": flags, "rate": RATE}, sort_keys=True)


def run(verbose=False):
    prev = GENESIS
    rows, failures = [], []
    fd, path = tempfile.mkstemp(prefix="hwsw_cpuvuln_", suffix=".jsonl")
    try:
        with os.fdopen(fd, "w") as fh:
            for name, fx, want_dec, want_flags in FIXTURES:
                dec, flags, codes = decide(fx)
                pack = pack_trits(codes)
                if unpack_trits(pack, len(codes)) != codes:
                    failures.append(name + ":pack_roundtrip")
                cur = close(prev, pack, _text(name, fx["cls"], dec, flags))
                row = {"row": name, "decision": dec, "flags": flags, "pack": pack.hex(), "prev": prev, "close": cur}
                fh.write(json.dumps(row, sort_keys=True) + "\n")
                rows.append(row)
                if dec != want_dec or flags != want_flags:
                    failures.append("%s: got %s %s want %s %s" % (name, dec, flags, want_dec, want_flags))
                if verbose:
                    print(json.dumps(row, sort_keys=True))
                prev = cur
        with open(path) as fh:
            if sum(1 for _ in fh) != len(FIXTURES):
                failures.append("tempfile_row_count")
    finally:
        os.remove(path)
    p = GENESIS
    for (name, fx, _, _), r in zip(FIXTURES, rows):
        dec, flags, codes = decide(fx)
        p = close(p, pack_trits(codes), _text(name, fx["cls"], dec, flags))
        if p != r["close"]:
            failures.append(name + ":chain")
    if any(FLAGS.values()):
        failures.append("flags_not_false")
    return {"seam": "cpu_vulnerabilities->i2sd_smt_admit", "roadmap": "ROADMAP #3 i2sd userspace", "bind": BIND,
            "rate": RATE, "flags": FLAGS, "rows": len(rows), "tip_close": prev,
            "pass": not failures, "failures": failures}


if __name__ == "__main__":
    demo = len(sys.argv) > 1 and sys.argv[1] == "demo"
    result = run(verbose=demo)
    print(json.dumps(result, sort_keys=True))
    sys.exit(0 if result["pass"] else 1)
