#!/usr/bin/env python3
"""Hardware-to-software seam emulator: clocksource -> i2sd monotonic deadline tick.

Roadmap item
  JuniorHome docs/ROADMAP.md item 3, "i2sd userspace - 127.0.0.1:8767. No
  docker.sock.", at the seam where the kernel clocksource decides how fine a
  monotonic deadline tick i2sd may use for its loopback request timeouts.
  Hardware classes: SBC arm64 (JuniorOS T4) and SFF host (JuniorHome T0).
  Not T13, not item 2 (no GGUF), not item 4 (no Asahi/MLX), not item 5. No
  other team file or earlier hwsw_* seam is imported, read, or wrapped; no
  clocksource file was covered before.

What it emulates
  In-memory fixtures shaped like
  /sys/devices/system/clocksource/clocksource0/current_clocksource and
  available_clocksource, as text the kernel would return. Rules, in order:
  1. Bind must be exactly 127.0.0.1:8767, else reject (bind_reject).
     docker_sock True -> reject (docker_sock).
  2. Class must be "sbc" or "sff", else hold (bad_class).
  3. Empty current, or current not listed in available -> hold (unparsed).
  4. current "jiffies" -> hold (jiffies_only): no usable fine clock.
  5. current in {hpet, acpi_pm} -> soft (slow_clocksource); tick 10 ms.
  6. current "tsc" with a fast alternative unlisted is still admit; an
     unknown clocksource name -> soft (unknown_clocksource); tick 10 ms.
  7. Otherwise admit (tsc, arch_sys_counter, kvm-clock); tick 1 ms on SFF,
     2 ms on SBC.
  Rows pack decision and check states as 2-bit trit codes (four per byte,
  I2_S order, first code in low bits) and chain with close rule
  sha256(prev || pack || text)[:16] at rate 0.05.

What it does not touch
  No real /sys or /proc reads, no clocksource writes, no clock_gettime, no
  sockets (binds are strings), no device opened, no network fetch, no
  subprocess, no model pull, no GGUF download. Rows live in memory only.
  Flags mint, socket, layer_one, fetch, ue5_launch all False. JuniorSolana
  and the profile repo are untouched.

How to run
  python3 scripts/hwsw_clocksource_i2sd_deadline_tick_seam.py        # self-test, JSON, exit 0 on pass
  python3 scripts/hwsw_clocksource_i2sd_deadline_tick_seam.py demo   # one line per fixture row
  Needs only Python 3.8+ stdlib.
"""
from __future__ import annotations

import hashlib
import json
import sys

RATE = 0.05
GENESIS = "0" * 16
BIND_OK = "127.0.0.1:8767"
FINE = {"tsc", "arch_sys_counter", "kvm-clock"}
SLOW = {"hpet", "acpi_pm"}
TICK_FINE = {"sff": 1, "sbc": 2}
FLAGS = {"mint": False, "socket": False, "layer_one": False, "fetch": False, "ue5_launch": False}


def close(prev: str, pack: bytes, text: str) -> str:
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
    """Return (decision, reason, tick_ms, codes)."""
    if fx.get("bind") != BIND_OK:
        return "reject", "bind_reject", 0, [0]
    if fx.get("docker_sock"):
        return "reject", "docker_sock", 0, [2, 0]
    if fx.get("cls") not in TICK_FINE:
        return "hold", "bad_class", 0, [2, 2, 0]
    cur = str(fx.get("current", "")).strip()
    avail = str(fx.get("available", "")).split()
    if not cur or cur not in avail:
        return "hold", "unparsed", 0, [2, 2, 0]
    if cur == "jiffies":
        return "hold", "jiffies_only", 0, [2, 2, 0]
    if cur in SLOW:
        return "soft", "slow_clocksource", 10, [2, 1, 1]
    if cur not in FINE:
        return "soft", "unknown_clocksource", 10, [2, 1, 1]
    return "admit", "ok", TICK_FINE[fx["cls"]], [2, 2, 2]


def fx(cls, cur, avail, bind=BIND_OK, **kw):
    d = dict(cls=cls, current=cur, available=avail, bind=bind)
    d.update(kw)
    return d


FIXTURES = [
    ("sff_tsc", fx("sff", "tsc\n", "tsc hpet acpi_pm\n"), "admit", 1),
    ("sbc_arch_counter", fx("sbc", "arch_sys_counter\n", "arch_sys_counter\n"), "admit", 2),
    ("sff_kvm_clock", fx("sff", "kvm-clock\n", "kvm-clock tsc acpi_pm\n"), "admit", 1),
    ("sff_hpet", fx("sff", "hpet\n", "hpet acpi_pm\n"), "soft", 10),
    ("sff_acpi_pm", fx("sff", "acpi_pm\n", "acpi_pm jiffies\n"), "soft", 10),
    ("sbc_unknown_clock", fx("sbc", "mystery\n", "mystery\n"), "soft", 10),
    ("sbc_jiffies", fx("sbc", "jiffies\n", "jiffies\n"), "hold", 0),
    ("current_not_available", fx("sff", "tsc\n", "hpet acpi_pm\n"), "hold", 0),
    ("empty_current", fx("sff", "\n", "tsc hpet\n"), "hold", 0),
    ("bad_class", fx("x86mac", "tsc", "tsc"), "hold", 0),
    ("bind_any", fx("sff", "tsc", "tsc", bind="0.0.0.0:8767"), "reject", 0),
    ("docker_sock", fx("sff", "tsc", "tsc", docker_sock=True), "reject", 0),
]


def run():
    prev, rows, fails = GENESIS, [], []
    for name, f_, want_d, want_t in FIXTURES:
        dec, reason, t, codes = decide(f_)
        pk = pack2(codes)
        prev = close(prev, pk, "%s|%s|%s|%d" % (name, dec, reason, t))
        rows.append({"name": name, "decision": dec, "reason": reason, "tick_ms": t, "pack": pk.hex(), "close": prev})
        if (dec, t) != (want_d, want_t):
            fails.append(name)
    pack_ok = pack2([2, 1, 0, 2]) == bytes([2 | (1 << 2) | (0 << 4) | (2 << 6)])
    return rows, fails, pack_ok, prev


if __name__ == "__main__":
    rows, fails, pack_ok, tip = run()
    if len(sys.argv) > 1 and sys.argv[1] == "demo":
        for r in rows:
            print("%-22s %-6s %-20s t=%d pack=%s close=%s" % (r["name"], r["decision"], r["reason"], r["tick_ms"], r["pack"], r["close"]))
    ok = not fails and pack_ok and not any(FLAGS.values())
    print(json.dumps({"rate": RATE, "bind": BIND_OK, "flags": FLAGS, "rows": len(rows),
                      "pack_order_ok": pack_ok, "fail": fails, "pass": ok, "tip_close": tip}))
    sys.exit(0 if ok else 1)
