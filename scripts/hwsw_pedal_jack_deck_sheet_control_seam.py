#!/usr/bin/env python3
"""Hardware-to-software seam emulator: JuniorDeck pedal jacks (sustain, foot, expression) -> Deck sheet control admit.

Roadmap item
  JuniorLLM docs/BETA_TO_OS.md, "Deck sheet" (Deck sheet package ports; USB
  sound/HID and the Deck controls go to JuniorDeck). JuniorHome
  config/deck_board.toml lists pedals = ["sustain", "foot", "expression"]
  on the JuniorDeck board class, and web3node/deck_channels.py names the
  same three pedal channels (sustain, foot, expression). JuniorHome
  docs/DECK_CHANNELS.md: host class is an SBC at 12 W, live stays false
  until a node is present. This seam is the pedal-jack layer only. It is not
  ROADMAP T13 (overnight owns it), not ROADMAP #3 i2sd sysfs, and not a
  re-run of the CV/gate, MIDI, USB HID, USB audio, ALSA, USB-C, backlight,
  EDID, inotify or runtime-PM Deck seams. No other team file or earlier
  hwsw_* seam is imported, read, or wrapped.

What it emulates
  In-memory fixtures of up to 3 pedal jacks. Each jack is a dict:
    sustain / foot (switch pedals):
      {"jack": "sustain"|"foot", "closed": bool, "polarity": "normal"|"inverted"}
      closed is the raw contact state as a jack-detect/GPIO read would give
      it; polarity "inverted" means a normally-closed pedal (pressed = open).
    expression (continuous pedal):
      {"jack": "expression", "raw": int, "bits": 10|12, "wiring": "trs"|"rts"}
      raw is an emulated ADC code; "rts" wiring swaps heel and toe, so the
      value is mirrored.
  Nothing is read from GPIO, an ADC, IIO, evdev or /dev.
  Per jack, in order:
  1. jack must be one of sustain, foot, expression and unique; else reject.
  2. Field missing -> absent (jack not plugged in).
  3. Switch: closed not bool or polarity not normal/inverted -> hold.
     pressed = closed if normal else not closed. Value 127 pressed, 0 released.
  4. Expression: bits must be 10 or 12, wiring trs or rts, raw an int in
     0..(2**bits - 1); else hold (unparsed / out_of_range).
     value = round(raw * 127 / (2**bits - 1)); rts mirrors to 127 - value.
  Sheet verdict:
    reject  bad Deck bind (must be exactly 127.0.0.1:8766), more than 3
            jacks, or any jack reject.
    hold    no present jack, or any jack hold.
    admit   at least one present jack and no hold/reject.
  live stays False; device not opened. Rows chain with close rule
  sha256(prev || pack || text)[:16] at rate 0.05. pack is 2-bit trit codes
  (0 absent/hold, 1 present, 2 reject), four per byte, low bits first.

What it does not touch
  No GPIO, ADC, IIO, evdev, /dev/input, /dev/snd or /dev/hidraw. No sockets:
  the Deck bind is the string 127.0.0.1:8766 and is never opened. No
  subprocess, no network fetch, no model pull, no GGUF download, no UE5.
  Nothing under ~/.juniorhome is read or written. Standard library only.
  Flags: mint, socket, layer_one, fetch, ue5_launch all False.
  JuniorSolana and the cloudcover95 profile repo are untouched.

How to run
  python3 scripts/hwsw_pedal_jack_deck_sheet_control_seam.py        # self-test, JSON, exit 0 on pass
  python3 scripts/hwsw_pedal_jack_deck_sheet_control_seam.py demo   # one line per fixture
  Needs only Python 3.8+ stdlib.
"""
from __future__ import annotations

import hashlib
import json
import sys

RATE = 0.05
GENESIS = "0" * 16
DECK_BIND = "127.0.0.1:8766"
JACKS = ("sustain", "foot", "expression")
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


def jack_state(j):
    """Return (state, value). state in present, absent, hold, reject."""
    name = j.get("jack")
    if name not in JACKS:
        return "reject", None
    if name in ("sustain", "foot"):
        if "closed" not in j:
            return "absent", None
        pol = j.get("polarity", "normal")
        if not isinstance(j["closed"], bool) or pol not in ("normal", "inverted"):
            return "hold", None
        pressed = j["closed"] if pol == "normal" else not j["closed"]
        return "present", 127 if pressed else 0
    if "raw" not in j:
        return "absent", None
    bits, wiring, raw = j.get("bits", 12), j.get("wiring", "trs"), j["raw"]
    if bits not in (10, 12) or wiring not in ("trs", "rts"):
        return "hold", None
    if isinstance(raw, bool) or not isinstance(raw, int):
        return "hold", None
    full = (1 << bits) - 1
    if not 0 <= raw <= full:
        return "hold", None
    value = int(round(raw * 127 / full))
    if wiring == "rts":
        value = 127 - value
    return "present", value


def decide(fx):
    """Return (verdict, values dict, codes)."""
    jacks = fx.get("jacks", [])
    if fx.get("bind", DECK_BIND) != DECK_BIND or len(jacks) > 3:
        return "reject", {}, [2]
    seen, states, values, codes = set(), [], {}, []
    for j in jacks:
        if j.get("jack") in seen:
            states.append("reject")
            codes.append(2)
            continue
        seen.add(j.get("jack"))
        st, val = jack_state(j)
        states.append(st)
        codes.append({"present": 1, "reject": 2}.get(st, 0))
        if st == "present":
            values[j["jack"]] = val
    if "reject" in states:
        return "reject", values, codes or [2]
    if "hold" in states or "present" not in states:
        return "hold", values, codes or [0]
    return "admit", values, codes


def sw(jack, closed=None, polarity="normal"):
    d = {"jack": jack, "polarity": polarity}
    if closed is not None:
        d["closed"] = closed
    return d


def ex(raw=None, bits=12, wiring="trs"):
    d = {"jack": "expression", "bits": bits, "wiring": wiring}
    if raw is not None:
        d["raw"] = raw
    return d


FIXTURES = [
    ("sustain_pressed_no", {"jacks": [sw("sustain", True)]}, "admit", {"sustain": 127}),
    ("sustain_released_no", {"jacks": [sw("sustain", False)]}, "admit", {"sustain": 0}),
    ("sustain_nc_pressed", {"jacks": [sw("sustain", False, "inverted")]}, "admit", {"sustain": 127}),
    ("foot_nc_released", {"jacks": [sw("foot", True, "inverted")]}, "admit", {"foot": 0}),
    ("expr_heel_12bit", {"jacks": [ex(0)]}, "admit", {"expression": 0}),
    ("expr_toe_12bit", {"jacks": [ex(4095)]}, "admit", {"expression": 127}),
    ("expr_mid_10bit", {"jacks": [ex(512, bits=10)]}, "admit", {"expression": 64}),
    ("expr_rts_toe", {"jacks": [ex(4095, wiring="rts")]}, "admit", {"expression": 0}),
    ("all_three", {"jacks": [sw("sustain", True), sw("foot", False), ex(2048)]}, "admit",
     {"sustain": 127, "foot": 0, "expression": 64}),
    ("one_absent_one_present", {"jacks": [sw("sustain"), ex(100)]}, "admit", {"expression": 3}),
    ("none_plugged", {"jacks": [sw("sustain"), ex()]}, "hold", {}),
    ("expr_over_range", {"jacks": [ex(5000)]}, "hold", {}),
    ("expr_bad_bits", {"jacks": [ex(100, bits=8)]}, "hold", {}),
    ("bad_polarity", {"jacks": [sw("foot", True, "auto")]}, "hold", {}),
    ("unknown_jack", {"jacks": [{"jack": "wah", "closed": True}]}, "reject", {}),
    ("duplicate_jack", {"jacks": [sw("sustain", True), sw("sustain", False)]}, "reject", {"sustain": 127}),
    ("bind_any", {"jacks": [sw("sustain", True)], "bind": "0.0.0.0:8766"}, "reject", {}),
]


def run():
    prev, rows, fails = GENESIS, [], []
    for name, f_, want_v, want_vals in FIXTURES:
        verdict, values, codes = decide(f_)
        pk = pack2(codes)
        text = "%s|%s|%s" % (name, verdict, json.dumps(values, sort_keys=True))
        prev = close(prev, pk, text)
        rows.append({"name": name, "verdict": verdict, "values": values, "pack": pk.hex(), "close": prev})
        if (verdict, values) != (want_v, want_vals):
            fails.append(name)
    pack_ok = pack2([2, 1, 0, 2]) == bytes([2 | (1 << 2) | (0 << 4) | (2 << 6)])
    chain_ok = close(GENESIS, pack2(decide(FIXTURES[0][1])[2]),
                     "%s|%s|%s" % (FIXTURES[0][0], rows[0]["verdict"], json.dumps(rows[0]["values"], sort_keys=True))) == rows[0]["close"]
    return rows, fails, pack_ok and chain_ok, prev


if __name__ == "__main__":
    rows, fails, checks_ok, tip = run()
    if len(sys.argv) > 1 and sys.argv[1] == "demo":
        for r in rows:
            print("%-24s %-6s %-40s pack=%s close=%s" % (r["name"], r["verdict"], json.dumps(r["values"], sort_keys=True), r["pack"], r["close"]))
    ok = not fails and checks_ok and not any(FLAGS.values())
    print(json.dumps({"rate": RATE, "bind": DECK_BIND, "flags": FLAGS, "rows": len(rows),
                      "checks_ok": checks_ok, "fail": fails, "pass": ok, "tip_close": tip, "live": False}))
    sys.exit(0 if ok else 1)
