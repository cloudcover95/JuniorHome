#!/usr/bin/env python3
"""Hardware-to-software seam emulator: TCP keepalive/fin_timeout sysctls -> i2sd idle-client reap deadline.

Roadmap item
  JuniorHome docs/ROADMAP.md item 3, "i2sd userspace - 127.0.0.1:8767. No
  docker.sock.", at the seam where kernel TCP timer sysctls decide how long a
  dead Deck sheet client (USB gadget unplugged, SBC suspended) keeps an i2sd
  loopback connection alive. Hardware classes: SBC arm64 (JuniorOS T4) and SFF
  host (JuniorHome T0). Not T13, not item 2 (no GGUF), not item 4 (no
  Asahi/MLX), not item 5. No other team file or earlier hwsw_* seam is
  imported, read, or wrapped; no tcp_keepalive/tcp_fin_timeout seam existed.

What it emulates
  In-memory fixtures shaped like /proc/sys/net/ipv4/tcp_keepalive_time,
  tcp_keepalive_intvl, tcp_keepalive_probes and tcp_fin_timeout as text the
  kernel would return. Rules, in order:
  1. Bind must be exactly 127.0.0.1:8767, else reject (bind_reject).
     docker_sock True -> reject (docker_sock).
  2. Class must be "sbc" or "sff", else hold (bad_class).
  3. Any value not parsing as a positive integer -> hold (unparsed).
  4. reap = time + intvl * probes (seconds until a silent peer is dropped).
     reap > class budget (SBC 1800, SFF 3600) -> soft (slow_reap); i2sd
     should set TCP_KEEPIDLE itself to min(time, budget // 4).
  5. fin_timeout > 120 -> soft (long_fin_timeout); port 8767 reuse delayed.
  6. Otherwise admit; reap deadline reported unchanged.
  Rows pack decision and check states as 2-bit trit codes (four per byte,
  I2_S order, first code in low bits) and chain with close rule
  sha256(prev || pack || text)[:16] at rate 0.05.

What it does not touch
  No real /proc or /sys reads, no sysctl writes, no sysctl binary, no
  sockets (binds are strings), no setsockopt, no device opened, no network
  fetch, no subprocess, no model pull, no GGUF download. Rows live in memory
  only. Flags mint, socket, layer_one, fetch, ue5_launch all False.
  JuniorSolana and the profile repo are untouched.

How to run
  python3 scripts/hwsw_tcp_keepalive_fin_timeout_i2sd_idle_reap_seam.py        # self-test, JSON, exit 0 on pass
  python3 scripts/hwsw_tcp_keepalive_fin_timeout_i2sd_idle_reap_seam.py demo   # one line per fixture row
  Needs only Python 3.8+ stdlib.
"""
from __future__ import annotations

import hashlib
import json
import sys

RATE = 0.05
GENESIS = "0" * 16
BIND_OK = "127.0.0.1:8767"
BUDGET = {"sbc": 1800, "sff": 3600}
FIN_MAX = 120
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


def parse(fx):
    """Return (time, intvl, probes, fin) or None."""
    try:
        vals = tuple(int(fx[k].strip()) for k in ("time", "intvl", "probes", "fin"))
    except (KeyError, ValueError, AttributeError):
        return None
    return vals if all(v > 0 for v in vals) else None


def decide(fx):
    """Return (decision, reason, reap_seconds, codes)."""
    if fx.get("bind") != BIND_OK:
        return "reject", "bind_reject", 0, [0]
    if fx.get("docker_sock"):
        return "reject", "docker_sock", 0, [2, 0]
    if fx.get("cls") not in BUDGET:
        return "hold", "bad_class", 0, [2, 2, 0]
    p = parse(fx)
    if p is None:
        return "hold", "unparsed", 0, [2, 2, 0]
    t, iv, pr, fin = p
    reap = t + iv * pr
    if reap > BUDGET[fx["cls"]]:
        return "soft", "slow_reap", reap, [1, 2, 2]
    if fin > FIN_MAX:
        return "soft", "long_fin_timeout", reap, [2, 1, 2]
    return "admit", "ok", reap, [2, 2, 2]


def fx(cls, t, iv, pr, fin, bind=BIND_OK, **kw):
    d = dict(cls=cls, time=t, intvl=iv, probes=pr, fin=fin, bind=bind)
    d.update(kw)
    return d


FIXTURES = [
    ("sff_linux_default", fx("sff", "7200\n", "75\n", "9\n", "60\n"), "soft", 7875),
    ("sff_tuned", fx("sff", "600\n", "30\n", "5\n", "60\n"), "admit", 750),
    ("sbc_tuned", fx("sbc", "300\n", "15\n", "4\n", "30\n"), "admit", 360),
    ("sbc_linux_default", fx("sbc", "7200\n", "75\n", "9\n", "60\n"), "soft", 7875),
    ("sbc_edge_budget", fx("sbc", "1500\n", "100\n", "3\n", "60\n"), "admit", 1800),
    ("sbc_just_over", fx("sbc", "1500\n", "100\n", "4\n", "60\n"), "soft", 1900),
    ("sff_long_fin", fx("sff", "600\n", "30\n", "5\n", "300\n"), "soft", 750),
    ("sff_fin_edge", fx("sff", "600\n", "30\n", "5\n", "120\n"), "admit", 750),
    ("bad_class", fx("x86mac", "600", "30", "5", "60"), "hold", 0),
    ("unparsed_probes", fx("sff", "600", "30", "many", "60"), "hold", 0),
    ("zero_intvl", fx("sff", "600", "0", "5", "60"), "hold", 0),
    ("bind_any", fx("sff", "600", "30", "5", "60", bind="0.0.0.0:8767"), "reject", 0),
    ("docker_sock", fx("sff", "600", "30", "5", "60", docker_sock=True), "reject", 0),
]


def run():
    prev, rows, fails = GENESIS, [], []
    for name, f_, want_d, want_r in FIXTURES:
        dec, reason, reap, codes = decide(f_)
        pk = pack2(codes)
        prev = close(prev, pk, "%s|%s|%s|%d" % (name, dec, reason, reap))
        rows.append({"name": name, "decision": dec, "reason": reason, "reap": reap, "pack": pk.hex(), "close": prev})
        if (dec, reap) != (want_d, want_r):
            fails.append(name)
    pack_ok = pack2([2, 1, 0, 2]) == bytes([2 | (1 << 2) | (0 << 4) | (2 << 6)])
    return rows, fails, pack_ok, prev


if __name__ == "__main__":
    rows, fails, pack_ok, tip = run()
    if len(sys.argv) > 1 and sys.argv[1] == "demo":
        for r in rows:
            print("%-20s %-6s %-17s reap=%d pack=%s close=%s" % (r["name"], r["decision"], r["reason"], r["reap"], r["pack"], r["close"]))
    ok = not fails and pack_ok and not any(FLAGS.values())
    print(json.dumps({"rate": RATE, "bind": BIND_OK, "flags": FLAGS, "rows": len(rows),
                      "pack_order_ok": pack_ok, "fail": fails, "pass": ok, "tip_close": tip}))
    sys.exit(0 if ok else 1)
