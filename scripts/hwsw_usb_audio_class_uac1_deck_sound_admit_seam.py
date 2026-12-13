#!/usr/bin/env python3
"""Hardware-to-software seam emulator: USB Audio Class descriptors -> JuniorDeck sound admit.

Roadmap item
  JuniorLLM docs/BETA_TO_OS.md, Deck sheet package ports (USB sound going to
  JuniorDeck), on the hardware class "USB sound/HID -> JuniorDeck". Not ROADMAP
  T13 (overnight owns it). Distinct from the ALSA PCM16 and USB HID seams: this one
  reads the raw USB descriptor bytes (class 0x01), not ALSA or HID data.

What it emulates
  In-memory USB configuration-descriptor byte strings (interface 0x01/0x02
  audio streaming, UAC1 class-specific AS_GENERAL and FORMAT_TYPE_I). It parses
  bytes with struct, then admits a device to the Deck sheet only if: audio class
  0x01, streaming subclass 0x02, PCM format tag 0x0001, 16 or 24 bit, rate in
  {44100, 48000}, 1 or 2 channels. Admitted devices get one row written with
  close rule sha256(prev || pack || text)[:16], where pack is real trit bytes
  (codes 0/1/2, three per byte) from emulated channel markers, at rate 0.05.
  Bind strings only: bitnetd 127.0.0.1:8765, i2sd 127.0.0.1:8767.

What it does not touch
  No /dev, /sys, /proc, libusb, ALSA, or real USB device; no sockets. No MLX or
  model. No SBC/T4, SFF/T0, MIDI, HID or spool path, and it does not wrap, test
  or re-derive any other team file or earlier seam file. Rows go to a tempfile
  removed after the run. Standard library only. Flags: mint, socket, layer_one,
  fetch, ue5_launch all False.

How to run
  python3 scripts/hwsw_usb_audio_class_uac1_deck_sound_admit_seam.py        # self-test, prints JSON
  python3 scripts/hwsw_usb_audio_class_uac1_deck_sound_admit_seam.py demo   # emulated rows
"""
from __future__ import annotations

import hashlib
import json
import struct
import sys
import tempfile
from pathlib import Path

RATE = 0.05
BIND = "127.0.0.1"
BITNETD = f"{BIND}:8765"
I2SD = f"{BIND}:8767"
GENESIS = "0" * 16
FLAGS = {"mint": False, "socket": False, "layer_one": False, "fetch": False, "ue5_launch": False}
OK_RATES = (44100, 48000)
OK_BITS = (16, 24)


def iface(num: int, alt: int, cls: int, sub: int) -> bytes:
    return struct.pack("<BBBBBBBBB", 9, 4, num, alt, 0, cls, sub, 0, 0)


def fmt_type1(ch: int, sub: int, bits: int, rate: int) -> bytes:
    return struct.pack("<BBBBBBB", 11, 0x24, 2, 1, ch, sub, bits) + b"\x01" + rate.to_bytes(3, "little")


def build(cls=1, sub=2, fmt_tag=1, ch=2, bits=16, rate=48000) -> bytes:
    gen = struct.pack("<BBBBBH", 7, 0x24, 1, 1, 1, fmt_tag)
    return iface(1, 1, cls, sub) + gen + fmt_type1(ch, bits // 8, bits, rate)


def parse(blob: bytes) -> dict:
    out = {"cls": None, "sub": None, "fmt_tag": None, "ch": None, "bits": None, "rate": None}
    i = 0
    while i + 2 <= len(blob):
        ln, typ = blob[i], blob[i + 1]
        if ln < 2 or i + ln > len(blob):
            return {"error": "truncated"}
        d = blob[i:i + ln]
        if typ == 4 and ln == 9:
            out["cls"], out["sub"] = d[5], d[6]
        elif typ == 0x24 and ln == 7 and d[2] == 1:
            out["fmt_tag"] = struct.unpack("<H", d[5:7])[0]
        elif typ == 0x24 and ln == 11 and d[2] == 2:
            out["ch"], out["bits"] = d[4], d[6]
            out["rate"] = int.from_bytes(d[8:11], "little")
        i += ln
    return out


def decide(blob: bytes) -> tuple[bool, str]:
    p = parse(blob)
    if "error" in p:
        return False, "descriptor_truncated"
    if p["cls"] != 1:
        return False, "not_audio_class"
    if p["sub"] != 2:
        return False, "not_streaming"
    if p["fmt_tag"] != 1:
        return False, "not_pcm"
    if p["bits"] not in OK_BITS:
        return False, "bad_bit_depth"
    if p["rate"] not in OK_RATES:
        return False, "bad_rate"
    if p["ch"] not in (1, 2):
        return False, "bad_channels"
    return True, "admit"


def pack_trits(codes: list[int]) -> bytes:
    out = bytearray()
    for k in range(0, len(codes), 3):
        c = (codes[k:k + 3] + [0, 0, 0])[:3]
        out.append(c[0] + 3 * c[1] + 9 * c[2])
    return bytes(out)


def row(prev: str, p: dict, text: str) -> dict:
    codes = [(p["ch"] + p["bits"] // 8 + j) % 3 for j in range(6)]
    pk = pack_trits(codes)
    close = hashlib.sha256(bytes.fromhex(prev) + pk + text.encode()).hexdigest()[:16]
    return {"text": text, "pack_hex": pk.hex(), "rate": RATE, "close": close, "bitnetd": BITNETD, "i2sd": I2SD}


def run_demo() -> list[dict]:
    rows, prev = [], GENESIS
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "deck_sound.jsonl"
        for name, blob in (("uac_48k_16_stereo", build()), ("uac_44k_24_mono", build(ch=1, bits=24, rate=44100))):
            ok, why = decide(blob)
            if ok:
                r = row(prev, parse(blob), name)
                path.write_text((path.read_text() if path.exists() else "") + json.dumps(r) + "\n")
                prev = r["close"]
                rows.append(r)
    return rows


def self_test() -> dict:
    checks = []

    def chk(name, cond):
        checks.append((name, bool(cond)))

    chk("admit_48k_16", decide(build())[0])
    chk("admit_44k_24_mono", decide(build(ch=1, bits=24, rate=44100))[0])
    chk("reject_hid_class", decide(build(cls=3)) == (False, "not_audio_class"))
    chk("reject_control_sub", decide(build(sub=1)) == (False, "not_streaming"))
    chk("reject_float_fmt", decide(build(fmt_tag=3)) == (False, "not_pcm"))
    chk("reject_8bit", decide(build(bits=8)) == (False, "bad_bit_depth"))
    chk("reject_96k", decide(build(rate=96000)) == (False, "bad_rate"))
    chk("reject_6ch", decide(build(ch=6)) == (False, "bad_channels"))
    chk("reject_truncated", decide(build()[:-3]) == (False, "descriptor_truncated"))
    chk("parse_rate", parse(build(rate=44100))["rate"] == 44100)
    chk("trits_in_range", all(b < 27 for b in pack_trits([0, 1, 2, 2, 2, 2])))
    rows = run_demo()
    chk("two_rows", len(rows) == 2)
    chk("chain_links", rows[1]["close"] == hashlib.sha256(bytes.fromhex(rows[0]["close"]) + bytes.fromhex(rows[1]["pack_hex"]) + rows[1]["text"].encode()).hexdigest()[:16])
    chk("close_len16", all(len(r["close"]) == 16 for r in rows))
    chk("rate_005", all(r["rate"] == 0.05 for r in rows))
    chk("loopback_only", BIND == "127.0.0.1" and "0.0.0.0" not in BITNETD + I2SD)
    chk("flags_false", not any(FLAGS.values()))
    passed = sum(1 for _, c in checks if c)
    return {"seam": "usb_audio_class_uac1_deck_sound_admit", "passed": passed, "total": len(checks),
            "failed": [n for n, c in checks if not c], "tip_close": rows[-1]["close"], "flags": FLAGS}


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "demo":
        print(json.dumps(run_demo(), indent=2))
    else:
        res = self_test()
        print(json.dumps(res, indent=2))
        sys.exit(0 if res["passed"] == res["total"] else 1)
