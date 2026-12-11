#!/usr/bin/env python3
"""Hardware-to-software seam emulator: USB MIDI class / DIN MIDI byte stream -> JuniorDeck sheet note admit.

Roadmap item
  JuniorLLM docs/BETA_TO_OS.md, "Deck sheet": Deck controls and Gaia helper
  stay separate; package ports JuniorLLM, AGI_SDK, JuniorOSai, JuniorOS,
  web3node, obsidian; device not opened. JuniorHome docs/DECK_MIDI.md names
  USB MIDI class and DIN MIDI and says nothing opens a port, and a dropped
  .mid yields up to 8 note-ons. This seam is the class-and-framing layer
  that sits before any such pack: given an emulated USB descriptor and an
  emulated MIDI byte stream, is the source a MIDI source, is the stream
  well framed, and does it carry note-ons the Deck sheet could admit.
  It is not ROADMAP #3 i2sd sysfs, not T13 (overnight build), and not a
  re-run of the USB sound (ALSA class 01), USB HID, USB-C CC, CV/gate,
  backlight, or EDID Deck seams, nor of the juniorctl PATH overlay seam.

What it emulates
  A fixture is {name, transport, desc, stream, open_port}.
  transport is "usb" or "din". desc (usb only) is {bInterfaceClass,
  bInterfaceSubClass}. stream is a list of ints 0..255 as the host would
  see them. open_port says whether the caller asked to open a MIDI port.
  Nothing is read from a device, /dev/snd, /dev/midi, or the inbox.
  Per fixture, in order:
  1. port: open_port true -> reject (port_open_requested). Nothing opens.
  2. class: usb needs bInterfaceClass 0x01 (audio) and bInterfaceSubClass
     0x03 (MIDIStreaming); otherwise hold (not_midi_class). din is a named
     MIDI transport and passes.
  3. framing: walk the stream.
     usb: bytes come in 4-byte USB-MIDI event packets. A short tail ->
       reject (truncated_usb_packet). CIN (low nibble of byte 0) must be
       one of 0x2..0xF and the cable number is ignored. CIN 0x5/0xF carry
       one byte, 0x2/0x6/0xC/0xD two, the rest three. Data bytes >= 0x80
       -> reject (data_byte_has_status_bit).
     din: serial MIDI. Status < 0xF8 sets running status; 0xF8..0xFF are
       realtime and may sit anywhere; 0xF0 starts SysEx until 0xF7; a
       data byte with no running status -> reject (data_without_status);
       stream ending mid-message -> reject (truncated_message); SysEx
       never closed -> reject (unterminated_sysex); 0xF4, 0xF5, 0xF9,
       0xFD are undefined -> reject (undefined_status).
  4. notes: count note-on messages (0x9n, velocity > 0). A note-on with
     velocity 0 is a note-off. Keep the first 8 notes, as DECK_MIDI caps
     the pack at 8 note-ons. Zero note-ons -> hold (no_note_on).
  Verdict: reject if any reject; else hold if any hold; else admit.
  The Deck sheet stays the string 127.0.0.1:8766 and is never opened.
  live stays False, device_open False, plugin_host False. Rows chain with
  close rule sha256(prev || pack || text)[:16] at rate 0.05. pack is
  2-bit trit codes (0 hold, 1 admit, 2 reject), four per byte, low bits
  first: one code per stage (port, class, framing, notes) then the verdict.

What it does not touch
  No MIDI port, no ALSA sequencer, no /dev, no socket, no inbox read or
  write. Does not import or run scripts/deck_midi_prod.py, web3node/
  deck_midi.py, or any other scripts/ file. No model, no GGUF, no network.
  Rows go to a tempfile removed after the run. Standard library only.
  Flags: mint, socket, layer_one, fetch, ue5_launch all False.

How to run
  python3 scripts/hwsw_midi_class_deck_sheet_note_admit_seam.py        # self-test, prints JSON
  python3 scripts/hwsw_midi_class_deck_sheet_note_admit_seam.py demo   # emulated rows
"""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile

RATE = 0.05
DECK_SHEET_BIND = "127.0.0.1:8766"
GENESIS = "0" * 16
NOTE_CAP = 8
STAGES = ("port", "class", "framing", "notes")
CODE = {"hold": 0, "admit": 1, "reject": 2}
FLAGS = {"mint": False, "socket": False, "layer_one": False, "fetch": False, "ue5_launch": False}

# USB-MIDI Code Index Number -> bytes used inside the 3-byte payload.
CIN_LEN = {0x2: 2, 0x3: 3, 0x4: 3, 0x5: 1, 0x6: 2, 0x7: 3,
           0x8: 3, 0x9: 3, 0xA: 3, 0xB: 3, 0xC: 2, 0xD: 2, 0xE: 3, 0xF: 1}
DIN_LEN = {0x8: 2, 0x9: 2, 0xA: 2, 0xB: 2, 0xC: 1, 0xD: 1, 0xE: 2}
SYS_LEN = {0xF1: 1, 0xF2: 2, 0xF3: 1, 0xF6: 0}
UNDEFINED = {0xF4, 0xF5, 0xF9, 0xFD}


def close(prev: str, pack: bytes, text: str) -> str:
    return hashlib.sha256(prev.encode("utf-8") + pack + text.encode("utf-8")).hexdigest()[:16]


def _done(stages: dict, verdict: str, why: str, notes: list) -> dict:
    return {"verdict": verdict, "why": why, "notes": notes[:NOTE_CAP],
            "note_ons": len(notes), "stages": stages}


def usb_messages(stream: list) -> tuple:
    if len(stream) % 4:
        return "reject", "truncated_usb_packet", []
    out = []
    sysex_open = False
    for i in range(0, len(stream), 4):
        pkt = stream[i:i + 4]
        cin = pkt[0] & 0x0F
        if cin not in CIN_LEN:
            return "reject", "bad_cin", []
        payload = pkt[1:1 + CIN_LEN[cin]]
        if cin in (0x4, 0x5, 0x6, 0x7):
            for b in payload:
                if b == 0xF0:
                    sysex_open = True
                elif b == 0xF7:
                    sysex_open = False
                elif b >= 0x80 and not (cin == 0x5 and b >= 0xF8):
                    return "reject", "sysex_status_byte", []
            if cin == 0x4:
                sysex_open = True
            continue
        if cin == 0xF and payload and payload[0] >= 0xF8:
            continue
        if not payload or payload[0] < 0x80:
            return "reject", "missing_status", []
        if any(b >= 0x80 for b in payload[1:]):
            return "reject", "data_byte_has_status_bit", []
        out.append(list(payload))
    if sysex_open:
        return "reject", "unterminated_sysex", []
    return "ok", out, []


def din_messages(stream: list) -> tuple:
    out, cur, running, sysex = [], [], None, False
    need = 0
    for b in stream:
        if b >= 0xF8:
            if b in UNDEFINED:
                return "reject", "undefined_status", []
            continue
        if sysex:
            if b == 0xF7:
                sysex = False
            elif b >= 0x80:
                return "reject", "sysex_status_byte", []
            continue
        if b >= 0x80:
            if cur and need:
                return "reject", "truncated_message", []
            if b == 0xF0:
                sysex, running = True, None
                continue
            if b in UNDEFINED:
                return "reject", "undefined_status", []
            hi = b >> 4
            if hi in DIN_LEN:
                need = DIN_LEN[hi]
            elif b in SYS_LEN:
                need = SYS_LEN[b]
            else:
                return "reject", "undefined_status", []
            running = b if hi in DIN_LEN else None
            cur = [b]
            if need == 0:
                out.append(cur)
                cur, need = [], 0
            continue
        if not cur:
            if running is None:
                return "reject", "data_without_status", []
            cur = [running]
            need = DIN_LEN[running >> 4]
        cur.append(b)
        need -= 1
        if need == 0:
            out.append(cur)
            cur = []
    if sysex:
        return "reject", "unterminated_sysex", []
    if cur and need:
        return "reject", "truncated_message", []
    return "ok", out, []


def evaluate(fx: dict) -> dict:
    stages = {}
    if fx.get("open_port"):
        stages["port"] = 2
        return _done(stages, "reject", "port_open_requested", [])
    stages["port"] = 1
    t = fx["transport"]
    if t == "usb":
        d = fx.get("desc") or {}
        if d.get("bInterfaceClass") != 0x01 or d.get("bInterfaceSubClass") != 0x03:
            stages["class"] = 0
            return _done(stages, "hold", "not_midi_class", [])
    elif t != "din":
        stages["class"] = 0
        return _done(stages, "hold", "unknown_transport", [])
    stages["class"] = 1
    stream = list(fx.get("stream") or [])
    if any((not isinstance(b, int)) or b < 0 or b > 255 for b in stream):
        stages["framing"] = 2
        return _done(stages, "reject", "byte_out_of_range", [])
    status, msgs, _ = usb_messages(stream) if t == "usb" else din_messages(stream)
    if status == "reject":
        stages["framing"] = 2
        return _done(stages, "reject", msgs, [])
    stages["framing"] = 1
    notes = [m[1] for m in msgs if (m[0] & 0xF0) == 0x90 and len(m) == 3 and m[2] > 0]
    if not notes:
        stages["notes"] = 0
        return _done(stages, "hold", "no_note_on", [])
    stages["notes"] = 1
    return _done(stages, "admit", "", notes)


MIDI_DESC = {"bInterfaceClass": 0x01, "bInterfaceSubClass": 0x03}
AUDIO_DESC = {"bInterfaceClass": 0x01, "bInterfaceSubClass": 0x02}
HID_DESC = {"bInterfaceClass": 0x03, "bInterfaceSubClass": 0x00}


def _usb(*triples):
    out = []
    for t in triples:
        out.extend(t)
    return out


FIXTURES = [
    {"name": "usb_note_on", "transport": "usb", "desc": MIDI_DESC,
     "stream": _usb((0x09, 0x90, 60, 100), (0x08, 0x80, 60, 0))},
    {"name": "din_note_on_running_status", "transport": "din",
     "stream": [0x90, 60, 100, 64, 90, 0x80, 60, 0]},
    {"name": "usb_audio_streaming_not_midi", "transport": "usb", "desc": AUDIO_DESC,
     "stream": _usb((0x09, 0x90, 60, 100))},
    {"name": "usb_hid_not_midi", "transport": "usb", "desc": HID_DESC, "stream": []},
    {"name": "usb_port_open_requested", "transport": "usb", "desc": MIDI_DESC,
     "stream": _usb((0x09, 0x90, 60, 100)), "open_port": True},
    {"name": "usb_truncated_packet", "transport": "usb", "desc": MIDI_DESC,
     "stream": [0x09, 0x90, 60]},
    {"name": "usb_bad_cin", "transport": "usb", "desc": MIDI_DESC,
     "stream": _usb((0x01, 0x00, 0x00, 0x00))},
    {"name": "usb_velocity_zero_is_note_off", "transport": "usb", "desc": MIDI_DESC,
     "stream": _usb((0x09, 0x90, 60, 0))},
    {"name": "usb_sysex_then_note", "transport": "usb", "desc": MIDI_DESC,
     "stream": _usb((0x04, 0xF0, 0x7E, 0x01), (0x05, 0xF7, 0x00, 0x00), (0x09, 0x91, 67, 80))},
    {"name": "usb_unterminated_sysex", "transport": "usb", "desc": MIDI_DESC,
     "stream": _usb((0x04, 0xF0, 0x7E, 0x01), (0x09, 0x90, 60, 100))},
    {"name": "din_data_without_status", "transport": "din", "stream": [60, 100]},
    {"name": "din_truncated_message", "transport": "din", "stream": [0x90, 60]},
    {"name": "din_realtime_inside_note", "transport": "din",
     "stream": [0x90, 60, 0xF8, 100, 0xFE]},
    {"name": "din_undefined_status", "transport": "din", "stream": [0xF4, 0x90, 60, 100]},
    {"name": "din_control_change_only", "transport": "din", "stream": [0xB0, 7, 100]},
    {"name": "din_nine_notes_capped_at_eight", "transport": "din",
     "stream": [0x90] + [b for n in range(48, 57) for b in (n, 64)]},
]


def build_row(prev: str, fx: dict) -> dict:
    res = evaluate(fx)
    codes = [res["stages"].get(s, 0) for s in STAGES] + [CODE[res["verdict"]]]
    while len(codes) % 4:
        codes.append(0)
    pack = bytes(sum(c << (2 * j) for j, c in enumerate(codes[i:i + 4])) for i in range(0, len(codes), 4))
    text = json.dumps({"fixture": fx["name"], "transport": fx["transport"], "verdict": res["verdict"],
                       "why": res["why"], "notes": res["notes"], "note_ons": res["note_ons"]}, sort_keys=True)
    return {
        "seam": "usb_midi_or_din->juniordeck_sheet_note_admit",
        "roadmap": "JuniorLLM docs/BETA_TO_OS.md Deck sheet (USB MIDI class / DIN MIDI, device not opened)",
        "fixture": fx["name"], "transport": fx["transport"], "deck_sheet_bind": DECK_SHEET_BIND,
        "verdict": res["verdict"], "why": res["why"], "notes": res["notes"], "note_ons": res["note_ons"],
        "live": False, "device_open": False, "plugin_host": False,
        "pack_hex": pack.hex(), "text": text, "rate": RATE, "prev": prev,
        "close": close(prev, pack, text), "fire": False, **FLAGS,
    }


def run(fixtures=FIXTURES) -> list:
    rows, prev = [], GENESIS
    for fx in fixtures:
        r = build_row(prev, fx)
        rows.append(r)
        prev = r["close"]
    return rows


EXPECTED = {
    "usb_note_on": ("admit", "", [60]),
    "din_note_on_running_status": ("admit", "", [60, 64]),
    "usb_audio_streaming_not_midi": ("hold", "not_midi_class", []),
    "usb_hid_not_midi": ("hold", "not_midi_class", []),
    "usb_port_open_requested": ("reject", "port_open_requested", []),
    "usb_truncated_packet": ("reject", "truncated_usb_packet", []),
    "usb_bad_cin": ("reject", "bad_cin", []),
    "usb_velocity_zero_is_note_off": ("hold", "no_note_on", []),
    "usb_sysex_then_note": ("admit", "", [67]),
    "usb_unterminated_sysex": ("reject", "unterminated_sysex", []),
    "din_data_without_status": ("reject", "data_without_status", []),
    "din_truncated_message": ("reject", "truncated_message", []),
    "din_realtime_inside_note": ("admit", "", [60]),
    "din_undefined_status": ("reject", "undefined_status", []),
    "din_control_change_only": ("hold", "no_note_on", []),
    "din_nine_notes_capped_at_eight": ("admit", "", [48, 49, 50, 51, 52, 53, 54, 55]),
}


def selftest() -> dict:
    rows = run()
    by = {r["fixture"]: r for r in rows}
    with tempfile.TemporaryDirectory() as td:
        p = td + "/midi_deck_rows.jsonl"
        with open(p, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, sort_keys=True) + "\n")
        with open(p, encoding="utf-8") as fh:
            assert [json.loads(x) for x in fh] == rows
    assert set(EXPECTED) == set(by)
    for k, (v, w, n) in EXPECTED.items():
        got = (by[k]["verdict"], by[k]["why"], by[k]["notes"])
        assert got == (v, w, n), (k, got)
    assert by["din_nine_notes_capped_at_eight"]["note_ons"] == 9
    prev = GENESIS
    for r in rows:
        pack = bytes.fromhex(r["pack_hex"])
        assert r["prev"] == prev and r["close"] == close(r["prev"], pack, r["text"])
        assert r["close"] != close(r["prev"], b"not-trit", r["text"])
        assert all(((pack[k // 4] >> (2 * (k % 4))) & 3) in (0, 1, 2) for k in range(len(STAGES) + 1))
        assert r["rate"] == RATE and r["fire"] is False and r["live"] is False
        assert r["device_open"] is False and r["plugin_host"] is False
        assert not any(r[k] for k in FLAGS)
        prev = r["close"]
    assert DECK_SHEET_BIND == "127.0.0.1:8766" and "0.0.0.0" not in DECK_SHEET_BIND
    return {"selftest": "pass", "rows": len(rows), "checks": len(EXPECTED),
            "admit": sorted(k for k, r in by.items() if r["verdict"] == "admit"),
            "tip_close": rows[-1]["close"], "rate": RATE, "bind": DECK_SHEET_BIND, **FLAGS}


def main(argv: list) -> int:
    print(json.dumps(run() if len(argv) > 1 and argv[1] == "demo" else selftest(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
