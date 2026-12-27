#!/usr/bin/env python3
"""Goldend protocol receipts: goldend-osai-omega/1.

Canonical form mirrors JuniorHome kernel/trit_mcp/gaia_receipt_emitter.py and
docs/GAIA_RECEIPT_STANDARD.md + docs/ECOSYSTEM_PROTOCOL.md:
- wire junior://osai/gaia.system, note.trit in {-1,0,1}, gamma, i2s_hex
- rate 0.05, bind 127.0.0.1, flags mint/socket/layer_one/model_pull/
  ue5_launch/train all false
- Flagstaff 6 votes (protocol, rate, flags, loopback, pack, structured note)
  must all pass before a receipt is emitted
- close = sha256(prev || pack_bytes || note)[:16], prev-chained JSONL rows
  under ~/.juniorhome/gaia_mesh/ when persisted by Home
"""
from __future__ import annotations
import datetime
import time
import hashlib
import json

PROTOCOL_ID = "goldend-osai-omega/1"
CANONICAL_RATE = 0.05
CANONICAL_BIND = "127.0.0.1"
WIRE = "junior://osai/gaia.system"
GENESIS = "0" * 16
# Land=JuniorOmega spatial (cad), Sea=hosted/sim sibling (media), Coord=Home (os)
RUNTIME = {"land": "cad", "sea": "media", "coordinator": "os"}


def canonical_close(prev: str, pack: bytes, note: str) -> str:
    h = hashlib.sha256()
    h.update(prev.encode("utf-8"))
    h.update(pack)
    h.update(note.encode("utf-8"))
    return h.hexdigest()[:16]


def flagstaff_votes(note: str, prev: str, pack: bytes,
                   invariants: dict | None = None) -> dict:
    inv = {"protocol": PROTOCOL_ID, "rate": CANONICAL_RATE, "mint": False,
           "socket": False, "layer_one": False, "model_pull": False,
           "ue5_launch": False, "train": False, "bind": CANONICAL_BIND}
    if invariants:
        inv.update(invariants)
    return {
        "v1_protocol_id": inv["protocol"] == PROTOCOL_ID,
        "v2_rate_005": abs(float(inv["rate"]) - CANONICAL_RATE) < 1e-9,
        "v3_safety_flags_locked": all(inv[k] is False for k in
                                      ("mint", "socket", "layer_one",
                                       "model_pull", "ue5_launch", "train")),
        "v4_loopback_127_only": inv["bind"] == CANONICAL_BIND,
        "v5_pack_bytes_valid": isinstance(pack, (bytes, bytearray)),
        "v6_structured_note": bool(note and len(note.strip()) >= 12 and len(prev) >= 7),
    }


class ReceiptChain:
    def __init__(self, team: str):
        self.team = team
        self.entries: list[dict] = []
        self.prev = GENESIS

    def emit(self, action: str, data: dict) -> dict:
        trit_hex = data.get("trit_hex", "")
        pack = bytes.fromhex(trit_hex) if trit_hex else b""
        # Semantic payload rides in the note so close binds it (tamper-evident).
        note = f"{self.team} {action} seq={len(self.entries)} " + \
            json.dumps(data, sort_keys=True, separators=(",", ":"))
        votes = flagstaff_votes(note, self.prev, pack)
        if not all(votes.values()):
            raise ValueError(f"Flagstaff denied receipt: {votes}")
        close = canonical_close(self.prev, pack, note)
        trits = [data.get(k) for k in ("throttle", "steer")]
        gamma = (sum(abs(t) for t in trits if isinstance(t, int)) / 2.0
                 if any(isinstance(t, int) for t in trits) else 0.0)
        entry = {
            "protocol": PROTOCOL_ID,
            "wire": WIRE,
            "ts": time.time(),  # GAIA_RECEIPT_STANDARD required float
            "ts_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "rate": CANONICAL_RATE,
            "train": False,
            "model_pull": False,
            "flags": {"mint": False, "socket": False, "fetch": False,
                      "layer_one": False, "model_pull": False,
                      "ue5_launch": False, "train": False, "auth": False, "db": False},
            "bind": CANONICAL_BIND,
            "prev": self.prev,
            "pack": pack.hex(),  # standard optional alias of pack_hex
            "pack_hex": pack.hex(),
            "i2s_hex": trit_hex,
            "note_trit": data.get("steer", 0),
            "gamma": gamma,
            "note": note,
            "team": self.team,
            "runtime": RUNTIME.get(self.team, "os"),
            "pin": "pin:probe-only",
            "action": action,
            "data": data,
            "votes_passed": 6,
            "close": close,
            "hash": close,  # alias for tool consumers
        }
        self.entries.append(entry)
        self.prev = close
        return entry

    @property
    def tip(self) -> str:
        return self.prev

    def verify(self) -> bool:
        prev = GENESIS
        for seq, e in enumerate(self.entries):
            pack = bytes.fromhex(e["pack_hex"]) if e["pack_hex"] else b""
            note = f"{e['team']} {e['action']} seq={seq} " + \
                json.dumps(e["data"], sort_keys=True, separators=(",", ":"))
            if e["prev"] != prev or e["note"] != note:
                return False
            if e["close"] != canonical_close(prev, pack, note):
                return False
            if not all(flagstaff_votes(note, prev, pack).values()):
                return False
            if e["protocol"] != PROTOCOL_ID or e["rate"] != CANONICAL_RATE \
                    or e["model_pull"] is not False:
                return False
            prev = e["close"]
        return prev == self.prev


# Canonical JuniorHome I2_S trit packing (gaia_bus): 0->00, +1->01, -1->10, LSB-first.
_TRIT_BITS = {0: 0b00, 1: 0b01, -1: 0b10}


def pack_trits(trits: list[int]) -> str:
    """Pack trits 4 per byte, LSB-first; return i2s_hex."""
    out = bytearray()
    for i in range(0, len(trits), 4):
        byte = 0
        for j, t in enumerate(trits[i:i + 4]):
            if t not in _TRIT_BITS:
                raise ValueError(f"non-trit {t}")
            byte |= _TRIT_BITS[t] << (2 * j)
        out.append(byte)
    return out.hex()


FLAGS = {"mint": False, "socket": False, "fetch": False, "layer_one": False,
         "model_pull": False, "ue5_launch": False, "train": False,
         "auth": False, "db": False}
PIN_STATUS = "pin:probe-only"  # probe-only / no-slot JuniorLandSea, media (not in 25-module registry)


def lean_read(path=None) -> dict:
    """Read ~/.juniorhome/os/lean.json if present; never write, never fetch.

    Missing/malformed file -> canonical defaults (rate 0.05, loopback, flags
    false). Flags in the file can never turn a locked flag on here.
    """
    import os
    from pathlib import Path
    p = Path(path) if path else Path(os.path.expanduser("~/.juniorhome/os/lean.json"))
    out = {"protocol": PROTOCOL_ID, "rate": CANONICAL_RATE,
           "bind": CANONICAL_BIND, "pin_status": PIN_STATUS,
           "flags": dict(FLAGS), "source": None}
    try:
        if p.is_file() and p.stat().st_size <= 65536:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                out["source"] = str(p)
                for k in ("image", "runtime", "watts_hint"):
                    if k in data:
                        out[k] = data[k]
    except (OSError, ValueError):
        pass
    return out


def gaia_receipt(note=None, prev=GENESIS) -> dict:
    """Deterministic Goldend hash-seal for landsea (no ledger write, no mint)."""
    pack_hex = pack_trits([1, 0, -1])
    _note = "landsea gaia_receipt i2s=" + pack_hex
    if note:
        _note += " " + str(note)
    assert len(_note) >= 12
    return {"protocol": PROTOCOL_ID, "module": "landsea.receipts",
            "ts": time.time(), "model_pull": False,
            "rate": CANONICAL_RATE, "bind": CANONICAL_BIND,
            "pin": PIN_STATUS, "pin_status": PIN_STATUS,
            "runtime": "media", "flags": dict(FLAGS), "prev": prev,
            "note": _note, "pack": pack_hex,
            "pack_hex": pack_hex, "i2s_hex": pack_hex,
            "close": canonical_close(prev, bytes.fromhex(pack_hex), _note)}


def selftest() -> dict:
    chain = ReceiptChain("coordinator")
    chain.emit("coord_handoff", {"throttle": 0, "steer": 1,
                                 "trit_hex": pack_trits([0, 1])})
    r = gaia_receipt()
    ok = (chain.verify() and r["rate"] == 0.05 and len(r["close"]) == 16
          and not any(r["flags"].values())
          and lean_read("/nonexistent/lean.json")["bind"] == "127.0.0.1")
    return {"ok": ok, "tip": chain.tip, "close": r["close"],
            "protocol": PROTOCOL_ID, "pin_status": PIN_STATUS}


if __name__ == "__main__":
    print(json.dumps(selftest(), indent=1))
