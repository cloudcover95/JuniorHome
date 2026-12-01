#!/usr/bin/env python3
"""Hardware-to-software seam emulator: fs.inotify limits -> Deck sheet package watch budget for i2sd.

Roadmap item
  JuniorHome docs/ROADMAP.md item 3, "i2sd userspace - 127.0.0.1:8767. No
  docker.sock.", at the seam where the kernel's inotify limits
  (/proc/sys/fs/inotify/max_user_watches, max_user_instances,
  max_queued_events) decide how many Deck sheet package directories i2sd
  may watch for hot reload. Hardware classes: SBC arm64 (JuniorOS T4) and
  SFF host (JuniorHome T0). Not T13, not item 2 (no GGUF), not item 4
  (no Asahi/MLX), not item 5. No other team file or earlier hwsw_* seam is
  imported, read, or wrapped; no inotify file was covered before.

What it emulates
  In-memory fixtures shaped like the three inotify sysctl values plus the
  watches and instances already used by other processes. Rules, in order:
  1. Bind must be exactly 127.0.0.1:8767, else reject (bind_reject).
     docker_sock True -> reject (docker_sock).
  2. Class must be "sbc" or "sff", else hold (bad_class).
  3. Any limit not a positive int, or used > limit -> hold (unparsed).
  4. No free instance -> hold (no_instance).
  5. Free watches < sheets wanted -> soft (watch_short): i2sd watches
     only what fits and polls the rest.
  6. max_queued_events < 1024 -> soft (small_queue): overflow likely.
  7. Otherwise admit.
  Sheets watched: SBC cap 16, SFF cap 64, capped by wanted and free
  watches; hold/reject gives 0. Rows pack decision and check states as
  2-bit trit codes (four per byte, I2_S order, first code in low bits) and
  chain with close rule sha256(prev || pack || text)[:16] at rate 0.05.

What it does not touch
  No real /proc or /sys reads, no sysctl writes, no inotify_init, no
  watches created, no systemd, no sockets (binds are strings), no device
  opened, no network fetch, no subprocess, no model pull, no GGUF
  download. Rows live in memory only. Flags mint, socket, layer_one,
  fetch, ue5_launch all False. JuniorSolana and the profile repo are
  untouched.

How to run
  python3 scripts/hwsw_inotify_limits_deck_sheet_watch_i2sd_seam.py        # self-test, JSON, exit 0 on pass
  python3 scripts/hwsw_inotify_limits_deck_sheet_watch_i2sd_seam.py demo   # one line per fixture row
  Needs only Python 3.8+ stdlib.
"""
from __future__ import annotations

import hashlib
import json
import sys

RATE = 0.05
GENESIS = "0" * 16
BIND_OK = "127.0.0.1:8767"
CLASS_CAP = {"sbc": 16, "sff": 64}
FLAGS = {"mint": False, "socket": False, "layer_one": False, "fetch": False, "ue5_launch": False}
DECISION_CODE = {"reject": 0, "hold": 0, "soft": 1, "admit": 2}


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


def _pos(v):
    return isinstance(v, int) and not isinstance(v, bool) and v > 0


def decide(fx):
    """Return (decision, reason, sheets, codes)."""
    def done(d, r, free, codes):
        n = 0
        if d in ("admit", "soft"):
            n = min(CLASS_CAP[fx["cls"]], fx.get("want", 999), free)
        return d, r, n, [DECISION_CODE[d]] + codes

    if fx.get("bind") != BIND_OK:
        return "reject", "bind_reject", 0, [0]
    if fx.get("docker_sock"):
        return "reject", "docker_sock", 0, [2, 0]
    if fx.get("cls") not in CLASS_CAP:
        return "hold", "bad_class", 0, [2, 2, 0]
    w, i, q = fx.get("max_watches"), fx.get("max_instances"), fx.get("max_queued")
    uw, ui = fx.get("used_watches", 0), fx.get("used_instances", 0)
    if not (_pos(w) and _pos(i) and _pos(q)) or not isinstance(uw, int) or not isinstance(ui, int) \
            or uw < 0 or ui < 0 or uw > w or ui > i:
        return "hold", "unparsed", 0, [2, 2, 2, 0]
    if ui >= i:
        return "hold", "no_instance", 0, [2, 2, 2, 0]
    free = w - uw
    if free < fx.get("want", 1):
        return done("soft", "watch_short", free, [2, 2, 2, 1])
    if q < 1024:
        return done("soft", "small_queue", free, [2, 2, 2, 1])
    return done("admit", "ok", free, [2, 2, 2, 2])


FIXTURES = [
    ("sbc_default", dict(cls="sbc", bind=BIND_OK, want=10, max_watches=8192, max_instances=128, max_queued=16384, used_watches=500, used_instances=4), "admit", 10),
    ("sff_big", dict(cls="sff", bind=BIND_OK, want=100, max_watches=524288, max_instances=1024, max_queued=16384, used_watches=1000, used_instances=9), "admit", 64),
    ("sbc_cap16", dict(cls="sbc", bind=BIND_OK, want=40, max_watches=8192, max_instances=128, max_queued=16384), "admit", 16),
    ("sbc_watch_short", dict(cls="sbc", bind=BIND_OK, want=10, max_watches=8192, max_instances=128, max_queued=16384, used_watches=8185, used_instances=3), "soft", 7),
    ("sff_small_queue", dict(cls="sff", bind=BIND_OK, want=20, max_watches=65536, max_instances=128, max_queued=256), "soft", 20),
    ("sff_no_instance", dict(cls="sff", bind=BIND_OK, want=5, max_watches=65536, max_instances=128, max_queued=16384, used_instances=128), "hold", 0),
    ("unparsed_zero", dict(cls="sbc", bind=BIND_OK, want=5, max_watches=0, max_instances=128, max_queued=16384), "hold", 0),
    ("bad_class", dict(cls="x86mac", bind=BIND_OK), "hold", 0),
    ("bind_any", dict(cls="sff", bind="0.0.0.0:8767"), "reject", 0),
    ("docker_sock", dict(cls="sff", bind=BIND_OK, docker_sock=True), "reject", 0),
]


def run():
    prev, rows, fails = GENESIS, [], []
    for name, fx, want_d, want_n in FIXTURES:
        d, reason, n, codes = decide(fx)
        pk = pack2(codes)
        prev = close(prev, pk, "%s|%s|%s|%d" % (name, d, reason, n))
        rows.append({"name": name, "decision": d, "reason": reason, "sheets": n, "pack": pk.hex(), "close": prev})
        if (d, n) != (want_d, want_n):
            fails.append(name)
    pack_ok = pack2([2, 1, 0, 2]) == bytes([2 | (1 << 2) | (0 << 4) | (2 << 6)])
    return rows, fails, pack_ok, prev


if __name__ == "__main__":
    rows, fails, pack_ok, tip = run()
    if len(sys.argv) > 1 and sys.argv[1] == "demo":
        for r in rows:
            print("%-18s %-6s %-12s sheets=%d pack=%s close=%s" % (r["name"], r["decision"], r["reason"], r["sheets"], r["pack"], r["close"]))
    ok = not fails and pack_ok and not any(FLAGS.values())
    print(json.dumps({"rate": RATE, "bind": BIND_OK, "flags": FLAGS, "rows": len(rows),
                      "pack_order_ok": pack_ok, "fail": fails, "pass": ok, "tip_close": tip}))
    sys.exit(0 if ok else 1)
