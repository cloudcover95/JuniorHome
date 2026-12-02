#!/usr/bin/env python3
"""Hardware-to-software seam emulator: USB runtime-PM (power/control, autosuspend) -> i2sd Deck feed admit.

Roadmap item
  JuniorHome docs/ROADMAP.md item 3, "i2sd userspace - 127.0.0.1:8767. No
  docker.sock.", at the seam where USB sound/HID devices bound for
  JuniorDeck report their runtime power-management state and decide whether
  i2sd keeps the Deck feed live, degrades it, or holds it. Hardware classes:
  SBC arm64 (JuniorOS T4) and SFF host (JuniorHome T0), USB sound/HID going
  to JuniorDeck. Not T13, not item 2 (no GGUF), not item 4 (no Asahi/MLX),
  not item 5. No other team file or earlier hwsw_* seam is imported, read,
  or wrapped; USB runtime-PM files were not covered before.

What it emulates
  In-memory fixtures shaped like /sys/bus/usb/devices/<dev>/power attributes:
  class ("audio" or "hid"), control ("on"/"auto"), autosuspend_delay_ms
  (int, -1 = never), runtime_status ("active"/"suspended"/"unsupported").
  Rules, in order:
  1. Bind must be exactly 127.0.0.1:8767, else reject (bind_reject).
     docker_sock True -> reject (docker_sock).
  2. Class must be "sbc" or "sff", else hold (bad_class).
  3. Any control/status outside the known words, or a delay that is not an
     int >= -1 -> hold (unparsed).
  4. No devices declared -> soft on SBC (no_usb_info), admit on SFF (headless).
  5. Any audio device with control=auto, delay under 2000 ms, and not
     "never" (-1): glitch risk -> soft (audio_autosuspend), half threads.
  6. Any device runtime_status=suspended -> soft (suspended): wake pending.
  7. Otherwise admit (pinned if every device is control=on, else ok).
  Threads: SBC 4, SFF 8, capped by wanted; soft halves (floor, min 1);
  hold/reject gives 0. Rows pack decision and check states as 2-bit trit
  codes (four per byte, I2_S order, first code in low bits) and chain with
  close rule sha256(prev || pack || text)[:16] at rate 0.05.

What it does not touch
  No real /sys or /proc reads, no writes to power/control, no /dev nodes,
  no udev, no lsusb, no systemd, no sockets (binds are strings), no device
  opened, no network fetch, no subprocess, no model pull, no GGUF download.
  Rows live in memory only. Flags mint, socket, layer_one, fetch, ue5_launch
  all False. JuniorSolana and the profile repo are untouched.

How to run
  python3 scripts/hwsw_usb_runtime_pm_deck_i2sd_feed_seam.py        # self-test, JSON, exit 0 on pass
  python3 scripts/hwsw_usb_runtime_pm_deck_i2sd_feed_seam.py demo   # one line per fixture row
  Needs only Python 3.8+ stdlib.
"""
from __future__ import annotations

import hashlib
import json
import sys

RATE = 0.05
GENESIS = "0" * 16
BIND_OK = "127.0.0.1:8767"
CLASS_THREADS = {"sbc": 4, "sff": 8}
FLAGS = {"mint": False, "socket": False, "layer_one": False, "fetch": False, "ue5_launch": False}
DECISION_CODE = {"reject": 0, "hold": 0, "soft": 1, "admit": 2}
CONTROLS = ("on", "auto")
STATUSES = ("active", "suspended", "unsupported")
KINDS = ("audio", "hid")
MIN_AUDIO_DELAY_MS = 2000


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


def _bad(d):
    delay = d.get("delay")
    return (d.get("kind") not in KINDS or d.get("control") not in CONTROLS
            or d.get("status") not in STATUSES
            or not isinstance(delay, int) or isinstance(delay, bool) or delay < -1)


def decide(fx):
    """Return (decision, reason, threads, codes)."""
    def done(d, r, codes):
        t = 0
        if d in ("admit", "soft"):
            t = min(CLASS_THREADS[fx["cls"]], fx.get("want", 99))
            if d == "soft":
                t = max(1, t // 2)
        return d, r, t, [DECISION_CODE[d]] + codes

    if fx.get("bind") != BIND_OK:
        return "reject", "bind_reject", 0, [0]
    if fx.get("docker_sock"):
        return "reject", "docker_sock", 0, [2, 0]
    if fx.get("cls") not in CLASS_THREADS:
        return "hold", "bad_class", 0, [2, 2, 0]
    devs = fx.get("devs", [])
    if any(_bad(d) for d in devs):
        return done("hold", "unparsed", [2, 2, 0])
    if not devs:
        if fx["cls"] == "sbc":
            return done("soft", "no_usb_info", [2, 2, 1])
        return done("admit", "headless", [2, 2, 2])
    for d in devs:
        if d["kind"] == "audio" and d["control"] == "auto" and 0 <= d["delay"] < MIN_AUDIO_DELAY_MS:
            return done("soft", "audio_autosuspend", [2, 2, 1])
    if any(d["status"] == "suspended" for d in devs):
        return done("soft", "suspended", [2, 2, 1])
    if all(d["control"] == "on" for d in devs):
        return done("admit", "pinned", [2, 2, 2])
    return done("admit", "ok", [2, 2, 2])


D = lambda k, c, dl, s: {"kind": k, "control": c, "delay": dl, "status": s}
FIXTURES = [
    ("sbc_audio_pinned", dict(cls="sbc", bind=BIND_OK, want=8, devs=[D("audio", "on", 2000, "active")]), "admit", 4),
    ("sff_hid_auto_ok", dict(cls="sff", bind=BIND_OK, want=8, devs=[D("hid", "auto", 500, "active")]), "admit", 8),
    ("sff_headless", dict(cls="sff", bind=BIND_OK, want=8, devs=[]), "admit", 8),
    ("sbc_no_usb_info", dict(cls="sbc", bind=BIND_OK, want=8, devs=[]), "soft", 2),
    ("sbc_audio_short_delay", dict(cls="sbc", bind=BIND_OK, want=8, devs=[D("audio", "auto", 500, "active")]), "soft", 2),
    ("sff_audio_never", dict(cls="sff", bind=BIND_OK, want=3, devs=[D("audio", "auto", -1, "active")]), "admit", 3),
    ("sff_suspended_one_thread", dict(cls="sff", bind=BIND_OK, want=1, devs=[D("hid", "auto", 2000, "suspended")]), "soft", 1),
    ("bad_class", dict(cls="x86mac", bind=BIND_OK, devs=[]), "hold", 0),
    ("unparsed_control", dict(cls="sff", bind=BIND_OK, devs=[D("audio", "maybe", 2000, "active")]), "hold", 0),
    ("bind_any", dict(cls="sff", bind="0.0.0.0:8767", devs=[]), "reject", 0),
    ("docker_sock", dict(cls="sff", bind=BIND_OK, docker_sock=True, devs=[]), "reject", 0),
]


def run():
    prev, rows, fails = GENESIS, [], []
    for name, fx, want_d, want_t in FIXTURES:
        d, reason, t, codes = decide(fx)
        pk = pack2(codes)
        prev = close(prev, pk, "%s|%s|%s|%d" % (name, d, reason, t))
        rows.append({"name": name, "decision": d, "reason": reason, "threads": t, "pack": pk.hex(), "close": prev})
        if (d, t) != (want_d, want_t):
            fails.append(name)
    pack_ok = pack2([2, 1, 0, 2]) == bytes([2 | (1 << 2) | (0 << 4) | (2 << 6)])
    return rows, fails, pack_ok, prev


if __name__ == "__main__":
    rows, fails, pack_ok, tip = run()
    if len(sys.argv) > 1 and sys.argv[1] == "demo":
        for r in rows:
            print("%-26s %-6s %-18s t=%d pack=%s close=%s" % (r["name"], r["decision"], r["reason"], r["threads"], r["pack"], r["close"]))
    ok = not fails and pack_ok and not any(FLAGS.values())
    print(json.dumps({"rate": RATE, "bind": BIND_OK, "flags": FLAGS, "rows": len(rows),
                      "pack_order_ok": pack_ok, "fail": fails, "pass": ok, "tip_close": tip}))
    sys.exit(0 if ok else 1)
