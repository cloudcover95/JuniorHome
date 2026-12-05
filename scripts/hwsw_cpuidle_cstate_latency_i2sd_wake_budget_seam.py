#!/usr/bin/env python3
"""Hardware-to-software seam emulator: cpuidle C-state exit latency -> i2sd wake budget.

Roadmap item
  JuniorHome docs/ROADMAP.md item 3, "i2sd userspace - 127.0.0.1:8767. No
  docker.sock.", at the seam where the deepest allowed cpuidle state decides
  the wake-up latency budget i2sd may promise a loopback request.
  Hardware classes: SBC arm64 (JuniorOS T4) and SFF host (JuniorHome T0).
  Not T13, not item 2 (no GGUF), not item 4 (no Asahi/MLX), not item 5. No
  other team file or earlier hwsw_* seam is imported, read, or wrapped; no
  cpuidle file was covered before.

What it emulates
  In-memory fixtures shaped like
  /sys/devices/system/cpu/cpuidle/current_driver and
  /sys/devices/system/cpu/cpu0/cpuidle/state*/{name,latency,disable}, as text
  the kernel would return (latency in microseconds). Rules, in order:
  1. Bind must be exactly 127.0.0.1:8767, else reject (bind_reject).
     docker_sock True -> reject (docker_sock).
  2. Class must be "sbc" or "sff", else hold (bad_class).
  3. Driver "none"/empty, or no parsable state -> hold (no_cpuidle).
  4. Any latency or disable value that is not an integer -> hold (unparsed).
  5. Worst exit latency over enabled states (disable == 0), ignoring POLL:
     <= 100 us -> admit, wake budget 1 ms
     <= 1000 us -> soft (deep_cstate), wake budget 5 ms
     > 1000 us -> hold (very_deep_cstate), budget 0.
     No enabled state left besides POLL -> admit (poll_only), budget 1 ms.
  Rows pack decision and check states as 2-bit trit codes (four per byte,
  I2_S order, first code in low bits) and chain with close rule
  sha256(prev || pack || text)[:16] at rate 0.05.

What it does not touch
  No real /sys or /proc reads, no cpuidle writes, no latency QoS device
  (/dev/cpu_dma_latency), no sockets (binds are strings), no device opened, no
  network fetch, no subprocess, no model pull, no GGUF download. Rows live in
  memory only. Flags mint, socket, layer_one, fetch, ue5_launch all False.
  JuniorSolana and the profile repo are untouched.

How to run
  python3 scripts/hwsw_cpuidle_cstate_latency_i2sd_wake_budget_seam.py        # self-test, JSON, exit 0 on pass
  python3 scripts/hwsw_cpuidle_cstate_latency_i2sd_wake_budget_seam.py demo   # one line per fixture row
  Needs only Python 3.8+ stdlib.
"""
from __future__ import annotations

import hashlib
import json
import sys

RATE = 0.05
GENESIS = "0" * 16
BIND_OK = "127.0.0.1:8767"
CLASSES = {"sbc", "sff"}
FLAGS = {"mint": False, "socket": False, "layer_one": False, "fetch": False, "ue5_launch": False}


def close(prev, pack, text):
    return hashlib.sha256(prev.encode("utf-8") + pack + text.encode("utf-8")).hexdigest()[:16]


def pack2(codes):
    codes = list(codes)
    while len(codes) % 4:
        codes.append(1)
    out = bytearray()
    for i in range(0, len(codes), 4):
        b = 0
        for j, c in enumerate(codes[i:i + 4]):
            assert c in (0, 1, 2)
            b |= c << (2 * j)
        out.append(b)
    return bytes(out)


def decide(fx):
    """Return (decision, reason, budget_ms, codes)."""
    if fx.get("bind") != BIND_OK:
        return "reject", "bind_reject", 0, [0]
    if fx.get("docker_sock"):
        return "reject", "docker_sock", 0, [2, 0]
    if fx.get("cls") not in CLASSES:
        return "hold", "bad_class", 0, [2, 2, 0]
    drv = str(fx.get("driver", "")).strip()
    states = fx.get("states") or []
    if drv in ("", "none") or not states:
        return "hold", "no_cpuidle", 0, [2, 2, 0]
    worst = 0
    for name, lat, dis in states:
        try:
            lat_i, dis_i = int(str(lat).strip()), int(str(dis).strip())
        except ValueError:
            return "hold", "unparsed", 0, [2, 2, 0]
        if name.strip() == "POLL" or dis_i != 0:
            continue
        worst = max(worst, lat_i)
    if worst <= 100:
        return "admit", "ok" if worst else "poll_only", 1, [2, 2, 2]
    if worst <= 1000:
        return "soft", "deep_cstate", 5, [2, 1, 1]
    return "hold", "very_deep_cstate", 0, [2, 2, 0]


def fx(cls, drv, states, bind=BIND_OK, **kw):
    d = dict(cls=cls, driver=drv, states=states, bind=bind)
    d.update(kw)
    return d


POLL = ("POLL", "0", "0")
FIXTURES = [
    ("sff_shallow", fx("sff", "intel_idle\n", [POLL, ("C1", "2", "0"), ("C1E", "10", "0")]), "admit", 1),
    ("sff_c6_enabled", fx("sff", "intel_idle\n", [POLL, ("C1", "2", "0"), ("C6", "170", "0")]), "soft", 5),
    ("sff_c6_disabled", fx("sff", "intel_idle\n", [POLL, ("C1", "2", "0"), ("C6", "170", "1")]), "admit", 1),
    ("sff_c10_deep", fx("sff", "intel_idle\n", [POLL, ("C10", "2500", "0")]), "hold", 0),
    ("sbc_wfi_only", fx("sbc", "psci_idle\n", [("WFI", "1", "0")]), "admit", 1),
    ("sbc_cluster_off", fx("sbc", "psci_idle\n", [("WFI", "1", "0"), ("cpu-sleep", "900", "0")]), "soft", 5),
    ("sbc_poll_only", fx("sbc", "haltpoll\n", [POLL]), "admit", 1),
    ("driver_none", fx("sff", "none\n", [POLL]), "hold", 0),
    ("empty_states", fx("sff", "intel_idle", []), "hold", 0),
    ("latency_garbage", fx("sbc", "psci_idle", [("WFI", "x", "0")]), "hold", 0),
    ("bad_class", fx("x86mac", "intel_idle", [POLL]), "hold", 0),
    ("bind_any", fx("sff", "intel_idle", [POLL], bind="0.0.0.0:8767"), "reject", 0),
    ("docker_sock", fx("sff", "intel_idle", [POLL], docker_sock=True), "reject", 0),
]


def run():
    prev, rows, fails = GENESIS, [], []
    for name, f_, want_d, want_b in FIXTURES:
        dec, reason, b, codes = decide(f_)
        pk = pack2(codes)
        prev = close(prev, pk, "%s|%s|%s|%d" % (name, dec, reason, b))
        rows.append({"name": name, "decision": dec, "reason": reason, "budget_ms": b, "pack": pk.hex(), "close": prev})
        if (dec, b) != (want_d, want_b):
            fails.append(name)
    pack_ok = pack2([2, 1, 0, 2]) == bytes([2 | (1 << 2) | (0 << 4) | (2 << 6)])
    return rows, fails, pack_ok, prev


if __name__ == "__main__":
    rows, fails, pack_ok, tip = run()
    if len(sys.argv) > 1 and sys.argv[1] == "demo":
        for r in rows:
            print("%-18s %-6s %-18s b=%d pack=%s close=%s" % (r["name"], r["decision"], r["reason"], r["budget_ms"], r["pack"], r["close"]))
    ok = not fails and pack_ok and not any(FLAGS.values())
    print(json.dumps({"rate": RATE, "bind": BIND_OK, "flags": FLAGS, "rows": len(rows),
                      "pack_order_ok": pack_ok, "fail": fails, "pass": ok, "tip_close": tip}))
    sys.exit(0 if ok else 1)
