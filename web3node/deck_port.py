"""Deck cad port. Loopback only. I2_S is a note, not a KEM."""
from __future__ import annotations

import json, time
from pathlib import Path

from trit_wave import pack_wave
from deck_usb import digitizer_ok, probe

MESH = Path.home() / ".juniorhome" / "gaia_mesh" / "deck.jsonl"


def analog_ok(cv: float, z_ohm: float) -> bool:
    return -5.0 <= cv <= 5.0 and 1.0 <= z_ohm <= 100_000.0


def gate(votes: list[bool]) -> bool:
    return len(votes) == 6 and all(votes)


def log_note(note: str, cv: float = 0.0, z_ohm: float = 10_000.0) -> dict:
    t0 = time.perf_counter()
    wave = pack_wave()
    ok = analog_ok(cv, z_ohm)
    usb = probe()
    row = {
        "protocol": "goldend-osai-omega/1",
        "rate": 0.05,
        "module": "cad",
        "note": note[:80],
        "analog_ok": ok,
        "usb": usb,
        "wave_sha3": wave["sha3"],
        "ms": round((time.perf_counter() - t0) * 1000.0, 4),
        "bind": "127.0.0.1",
        "trit_mcu": False,
        "ml_kem": False,
        "ue5_launch": False,
        "model_pull": False,
        "live": False,
    }
    votes = [
        row["protocol"] == "goldend-osai-omega/1",
        row["rate"] == 0.05 and ok,
        all(row[k] is False for k in ("trit_mcu", "ml_kem", "ue5_launch", "model_pull", "live")),
        row["bind"] == "127.0.0.1",
        isinstance(row["wave_sha3"], str) and len(row["wave_sha3"]) >= 16,
        bool(note and note.strip()),
    ]
    staff = gate(votes)
    row["flagstaff"] = staff
    row["digitizer"] = digitizer_ok(ok, staff, usb)
    target = MESH
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
    except OSError:
        fb = Path(__file__).resolve().parents[1] / "archive" / "gaia_mesh_local" / "deck.jsonl"
        fb.parent.mkdir(parents=True, exist_ok=True)
        with fb.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
    return row


if __name__ == "__main__":
    print(json.dumps(log_note("deck port tick"), indent=2))
