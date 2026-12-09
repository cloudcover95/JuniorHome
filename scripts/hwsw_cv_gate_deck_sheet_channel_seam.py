#!/usr/bin/env python3
"""Hardware-to-software seam emulator: JuniorDeck CV/gate jacks -> Deck sheet channel admit.

Roadmap item
  JuniorLLM docs/BETA_TO_OS.md, "Deck sheet" (Deck controls and Gaia helper
  stay separate; package ports JuniorLLM, AGI_SDK, JuniorOSai, JuniorOS,
  web3node, obsidian; vault not synced; device not opened). The analog
  window comes from JuniorHome docs/DECK_ROADMAP.md Phase 2: CV +/-5 V,
  Z 10 kOhm, analog before digitizer. JuniorHome docs/DECK_BOARD.md lists
  8 CV/gate jacks on the JuniorDeck board class; docs/DECK_CHANNELS.md says
  the host class is an SBC at 12 W and live stays false until a node is
  present. This seam is the CV/gate jack layer only. It is not ROADMAP T13
  (overnight owns it), not ROADMAP #3 i2sd sysfs, and not a re-run of the
  USB-C, USB HID, ALSA, backlight, or EDID Deck seams.

What it emulates
  In-memory fixtures of up to 8 CV/gate jacks. Each jack is a dict:
  {index 0..7, role "cv"|"gate", volts, z_ohm}. Nothing is sampled from an
  ADC, a sound card, or /dev.
  Per jack, in order:
  1. index must be an int in 0..7 and unique in the fixture; else reject.
  2. role must be "cv" or "gate"; else hold (unknown_role).
  3. volts missing -> absent (the jack is not present).
  4. volts not a finite number -> hold (unparsed).
  5. role cv: volts in [-5.0, 5.0] -> cv_ok; outside -> reject (cv_overrange).
  6. role gate: volts < 0 or > 5.0 -> reject (gate_overrange);
     0.0..0.8 -> gate_low; 2.4..5.0 -> gate_high;
     between 0.8 and 2.4 -> hold (gate_indeterminate).
  7. z_ohm missing -> z_unspecified (does not block). Not finite or <= 0 ->
     hold (z_unparsed). Inside 8000..12000 (10 kOhm +/-20%) -> z_ok.
     Otherwise -> hold (z_off_nominal).
  Sheet verdict:
    reject  bad Deck bind (must be exactly 127.0.0.1:8766), more than 8
            jacks, or any jack reject.
    hold    no present jack, or any jack hold.
    admit   at least one present jack and no hold/reject.
  A present jack is cv_ok, gate_low, or gate_high with impedance not held.
  digitizer stays False (analog window only; device not opened). live stays
  False. Rows chain with close rule sha256(prev || pack || text)[:16] at
  rate 0.05. pack is 2-bit trit codes (0 absent/hold, 1 present, 2 reject),
  four per byte, low bits first.

What it does not touch
  No ADC, /dev/snd, /dev/hidraw, GPIO, or CV hardware. No sockets: the Deck
  bind is the string 127.0.0.1:8766 and is never opened. Does not import or
  re-run web3node/deck_*.py, scripts/deck_*_prod.py, ports/*, or any earlier
  scripts/hwsw_* seam. No model, no GGUF, no network. Rows go to a tempfile
  removed after the run. Standard library only.
  Flags: mint, socket, layer_one, fetch, ue5_launch all False.

How to run
  python3 scripts/hwsw_cv_gate_deck_sheet_channel_seam.py         # self-test, prints JSON
  python3 scripts/hwsw_cv_gate_deck_sheet_channel_seam.py demo    # emulated jack rows
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import tempfile

RATE = 0.05
DECK_BIND = "127.0.0.1:8766"
GENESIS = "0" * 16
JACK_COUNT = 8
CV_MIN = -5.0
CV_MAX = 5.0
GATE_LOW_MAX = 0.8
GATE_HIGH_MIN = 2.4
GATE_HIGH_MAX = 5.0
Z_NOMINAL = 10000.0
Z_LO = 8000.0
Z_HI = 12000.0
FLAGS = {
    "mint": False,
    "socket": False,
    "layer_one": False,
    "fetch": False,
    "ue5_launch": False,
}


def close(prev: str, pack: bytes, text: str) -> str:
    return hashlib.sha256(prev.encode("utf-8") + pack + text.encode("utf-8")).hexdigest()[:16]


def _finite(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def classify_jack(jack: dict, seen: set) -> dict:
    idx = jack.get("index")
    role = jack.get("role")
    volts = jack.get("volts", None)
    z_ohm = jack.get("z_ohm", None)
    flags = []

    if not isinstance(idx, int) or isinstance(idx, bool) or idx < 0 or idx >= JACK_COUNT:
        return {"index": idx, "role": role, "state": "reject", "why": "bad_index", "present": False}
    if idx in seen:
        return {"index": idx, "role": role, "state": "reject", "why": "duplicate_index", "present": False}
    seen.add(idx)

    if role not in ("cv", "gate"):
        return {"index": idx, "role": role, "state": "hold", "why": "unknown_role", "present": False}

    if volts is None:
        return {"index": idx, "role": role, "state": "absent", "why": "no_reading", "present": False}
    if not _finite(volts):
        return {"index": idx, "role": role, "state": "hold", "why": "unparsed", "present": False}

    v = float(volts)
    if role == "cv":
        if v < CV_MIN or v > CV_MAX:
            level, state, why = "overrange", "reject", "cv_overrange"
        else:
            level, state, why = "cv_ok", "present", ""
    else:
        if v < 0.0 or v > GATE_HIGH_MAX:
            level, state, why = "overrange", "reject", "gate_overrange"
        elif v <= GATE_LOW_MAX:
            level, state, why = "gate_low", "present", ""
        elif v >= GATE_HIGH_MIN:
            level, state, why = "gate_high", "present", ""
        else:
            level, state, why = "indeterminate", "hold", "gate_indeterminate"

    z_state = "z_unspecified"
    if z_ohm is not None:
        if not _finite(z_ohm) or float(z_ohm) <= 0:
            z_state = "z_unparsed"
        elif Z_LO <= float(z_ohm) <= Z_HI:
            z_state = "z_ok"
        else:
            z_state = "z_off_nominal"
    if state == "present" and z_state in ("z_unparsed", "z_off_nominal"):
        state, why = "hold", z_state

    return {
        "index": idx,
        "role": role,
        "volts": v,
        "level": level,
        "z_state": z_state,
        "state": state,
        "why": why,
        "present": state == "present",
    }


def sheet_verdict(bind: str, jacks: list) -> dict:
    if bind != DECK_BIND:
        return {"verdict": "reject", "why": "bind_reject", "present": 0}
    if len(jacks) > JACK_COUNT:
        return {"verdict": "reject", "why": "too_many_jacks", "present": 0}
    seen: set = set()
    classified = [classify_jack(j, seen) for j in jacks]
    present = sum(1 for j in classified if j["present"])
    if any(j["state"] == "reject" for j in classified):
        why = next(j["why"] for j in classified if j["state"] == "reject")
        verdict = "reject"
    elif any(j["state"] == "hold" for j in classified):
        why = next(j["why"] for j in classified if j["state"] == "hold")
        verdict = "hold"
    elif present == 0:
        verdict, why = "hold", "no_jack_present"
    else:
        verdict, why = "admit", ""
    return {"verdict": verdict, "why": why, "present": present, "jacks": classified}


def pack_trits(classified: list, verdict: str) -> bytes:
    code = {"absent": 0, "hold": 0, "present": 1, "reject": 2}
    codes = [code.get(j["state"], 0) for j in classified]
    codes.append({"hold": 0, "admit": 1, "reject": 2}[verdict])
    while len(codes) % 4:
        codes.append(0)
    out = bytearray()
    for i in range(0, len(codes), 4):
        b = 0
        for j, c in enumerate(codes[i:i + 4]):
            if c not in (0, 1, 2):
                raise AssertionError("trit code")
            b |= c << (2 * j)
        out.append(b)
    return bytes(out)


def unpack_trits(pack: bytes, n: int) -> list[int]:
    return [(pack[k // 4] >> (2 * (k % 4))) & 3 for k in range(n)]


FIXTURES = [
    {
        "name": "eight_cv_nominal",
        "bind": DECK_BIND,
        "jacks": [
            {"index": i, "role": "cv", "volts": (-5.0 + i * 1.25), "z_ohm": 10000}
            for i in range(8)
        ],
    },
    {
        "name": "gate_high",
        "bind": DECK_BIND,
        "jacks": [{"index": 0, "role": "gate", "volts": 5.0, "z_ohm": 10000}],
    },
    {
        "name": "gate_low",
        "bind": DECK_BIND,
        "jacks": [{"index": 1, "role": "gate", "volts": 0.0, "z_ohm": 10000}],
    },
    {
        "name": "cv_overrange",
        "bind": DECK_BIND,
        "jacks": [{"index": 2, "role": "cv", "volts": 5.5, "z_ohm": 10000}],
    },
    {
        "name": "gate_indeterminate",
        "bind": DECK_BIND,
        "jacks": [{"index": 3, "role": "gate", "volts": 1.5, "z_ohm": 10000}],
    },
    {
        "name": "z_off_nominal",
        "bind": DECK_BIND,
        "jacks": [{"index": 4, "role": "cv", "volts": 1.0, "z_ohm": 1000}],
    },
    {
        "name": "bad_bind",
        "bind": "0.0.0.0:8766",
        "jacks": [{"index": 0, "role": "cv", "volts": 0.0, "z_ohm": 10000}],
    },
    {"name": "empty", "bind": DECK_BIND, "jacks": []},
    {
        "name": "duplicate_index",
        "bind": DECK_BIND,
        "jacks": [
            {"index": 0, "role": "cv", "volts": 1.0, "z_ohm": 10000},
            {"index": 0, "role": "gate", "volts": 5.0, "z_ohm": 10000},
        ],
    },
    {
        "name": "boundary_pm5",
        "bind": DECK_BIND,
        "jacks": [
            {"index": 6, "role": "cv", "volts": -5.0, "z_ohm": 8000},
            {"index": 7, "role": "cv", "volts": 5.0, "z_ohm": 12000},
        ],
    },
    {
        "name": "mixed_cv_gate",
        "bind": DECK_BIND,
        "jacks": [
            {"index": 0, "role": "cv", "volts": -2.5, "z_ohm": 10000},
            {"index": 1, "role": "gate", "volts": 4.8, "z_ohm": 10000},
        ],
    },
]


def build_row(prev: str, fx: dict) -> dict:
    sheet = sheet_verdict(fx["bind"], fx["jacks"])
    classified = sheet.get("jacks", [])
    pack = pack_trits(classified, sheet["verdict"])
    text = json.dumps(
        {
            "fixture": fx["name"],
            "bind": fx["bind"],
            "verdict": sheet["verdict"],
            "why": sheet["why"],
            "present": sheet["present"],
            "jacks": classified,
        },
        sort_keys=True,
    )
    return {
        "seam": "cv_gate_jacks->juniordeck_sheet_channel",
        "roadmap": "JuniorLLM docs/BETA_TO_OS.md Deck sheet",
        "fixture": fx["name"],
        "bind": fx["bind"],
        "sheet": {
            "verdict": sheet["verdict"],
            "why": sheet["why"],
            "present": sheet["present"],
            "digitizer": False,
            "live": False,
            "device_opened": False,
            "vault_synced": False,
        },
        "jacks": classified,
        "pack_hex": pack.hex(),
        "text": text,
        "rate": RATE,
        "prev": prev,
        "close": close(prev, pack, text),
        "fire": False,
        **FLAGS,
    }


def run(fixtures=FIXTURES) -> list[dict]:
    rows, prev = [], GENESIS
    for fx in fixtures:
        row = build_row(prev, fx)
        rows.append(row)
        prev = row["close"]
    return rows


def selftest() -> dict:
    rows = run()
    by = {r["fixture"]: r for r in rows}
    with tempfile.TemporaryDirectory() as td:
        path = td + "/cv_gate_deck_rows.jsonl"
        with open(path, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, sort_keys=True) + "\n")
        with open(path, encoding="utf-8") as fh:
            back = [json.loads(line) for line in fh]
        assert back == rows

    assert by["eight_cv_nominal"]["sheet"]["verdict"] == "admit"
    assert by["eight_cv_nominal"]["sheet"]["present"] == 8
    assert by["gate_high"]["jacks"][0]["level"] == "gate_high"
    assert by["gate_high"]["sheet"]["verdict"] == "admit"
    assert by["gate_low"]["jacks"][0]["level"] == "gate_low"
    assert by["cv_overrange"]["sheet"]["verdict"] == "reject"
    assert by["cv_overrange"]["sheet"]["why"] == "cv_overrange"
    assert by["gate_indeterminate"]["sheet"]["verdict"] == "hold"
    assert by["z_off_nominal"]["sheet"]["verdict"] == "hold"
    assert by["z_off_nominal"]["sheet"]["why"] == "z_off_nominal"
    assert by["bad_bind"]["sheet"]["verdict"] == "reject"
    assert by["bad_bind"]["sheet"]["why"] == "bind_reject"
    assert by["empty"]["sheet"]["verdict"] == "hold"
    assert by["empty"]["sheet"]["why"] == "no_jack_present"
    assert by["duplicate_index"]["sheet"]["verdict"] == "reject"
    assert by["duplicate_index"]["sheet"]["why"] == "duplicate_index"
    assert by["boundary_pm5"]["sheet"]["verdict"] == "admit"
    assert by["mixed_cv_gate"]["sheet"]["verdict"] == "admit"
    assert by["mixed_cv_gate"]["sheet"]["present"] == 2

    prev = GENESIS
    for r in rows:
        assert r["prev"] == prev
        pack = bytes.fromhex(r["pack_hex"])
        n = len(r["jacks"]) + 1
        codes = unpack_trits(pack, n)
        assert all(c in (0, 1, 2) for c in codes)
        assert r["close"] == close(r["prev"], pack, r["text"])
        assert r["close"] != close(r["prev"], b"not-trit", r["text"])
        assert r["rate"] == RATE and r["fire"] is False
        assert not any(r[k] for k in FLAGS)
        sheet = r["sheet"]
        assert sheet["digitizer"] is False and sheet["live"] is False
        assert sheet["device_opened"] is False and sheet["vault_synced"] is False
        assert "0.0.0.0" not in DECK_BIND
        prev = r["close"]

    return {
        "selftest": "pass",
        "rows": len(rows),
        "admit": sorted(k for k, r in by.items() if r["sheet"]["verdict"] == "admit"),
        "hold": sorted(k for k, r in by.items() if r["sheet"]["verdict"] == "hold"),
        "reject": sorted(k for k, r in by.items() if r["sheet"]["verdict"] == "reject"),
        "tip_close": rows[-1]["close"],
        "rate": RATE,
        "bind": DECK_BIND,
        **FLAGS,
    }


def main(argv: list[str]) -> int:
    if len(argv) > 1 and argv[1] == "demo":
        print(json.dumps(run(), indent=2))
    else:
        print(json.dumps(selftest(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
