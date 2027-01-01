# SPDX-License-Identifier: MIT
"""JuniorCloud rails -> MCE. Stdlib, no I/O, deterministic.

Cloud 2026-12-31: GPIO boards, USB-C at least, what else --
I2C/SPI/UART/PWM. All those rails were missing to MCE.
This codifies the binding. Planner only: nothing actuates,
nothing opens a device. Wiring is not recorded as done.

Inventory (recorded): Pi 5, Pico, Zero 2 W, ESP32,
ATmega32U4, Teensy 4.1, MPU-6050. Boards exist; no rail
wiring to MCE is recorded. wired=false, actuate=false sealed.

MCE strand-qualified only (STATE.md), bare MCE refused:
- temporals: timing rails -- PWM freq, UART baud, I2C/SPI clock
- actives: state rails -- GPIO level, PWM duty, USB-C PD contract
A rail plan must name its strand; timing and state never mix
in one record without both named.

Logic levels: Pi/Pico/ESP32/Teensy 3.3V, ATmega32U4 5V.
Crossing 5V -> 3.3V without a level shifter is a pore deny,
never a warning. Trit on GPIO: +1 drive high, -1 drive low,
0 hi-z (released, not 0V) -- deadband is electrical here.
USB-C PD contracts 5/9/15/20V count at contract watts
against the ~45W envelope, same rule as PoE PSE watts.
I2C 7-bit addr collision, SPI CS reuse, UART baud mismatch,
PWM channel reuse, GPIO pin reuse: plan conflicts, reported.
Common ground required on every non-USB rail.
Sealed: fetch/socket/train/model_pull/actuate/wired=false.
JUNIOR_SVD=0. Integers only in seals, close-linked records.
"""
import hashlib
import json

FLAGS = {"fetch": False, "socket": False, "train": False,
         "model_pull": False, "actuate": False, "wired": False}
ENVELOPE_MW = 45000
STRANDS = ("temporals", "actives")

BOARDS = {  # logic_mv, gpio pins, pwm ch, recorded inventory
    "pi5": {"logic_mv": 3300, "gpio": 28, "pwm": 2},
    "pico": {"logic_mv": 3300, "gpio": 26, "pwm": 16},
    "zero2w": {"logic_mv": 3300, "gpio": 28, "pwm": 2},
    "esp32": {"logic_mv": 3300, "gpio": 30, "pwm": 16},
    "atmega32u4": {"logic_mv": 5000, "gpio": 20, "pwm": 7},
    "teensy41": {"logic_mv": 3300, "gpio": 42, "pwm": 35},
}
RAILS = {
    "gpio": {"strand": "actives", "wires": 1, "gnd": True},
    "usbc": {"strand": "actives", "wires": 2, "gnd": False},
    "i2c": {"strand": "temporals", "wires": 2, "gnd": True,
            "clocks_hz": (100000, 400000, 1000000)},
    "spi": {"strand": "temporals", "wires": 4, "gnd": True,
            "modes": (0, 1, 2, 3)},
    "uart": {"strand": "temporals", "wires": 2, "gnd": True,
             "bauds": (9600, 57600, 115200, 230400, 921600)},
    "pwm": {"strand": "temporals", "wires": 1, "gnd": True},
}
PD_MV = (5000, 9000, 15000, 20000)  # USB-C PD contract steps
TRIT_GPIO = {1: "drive_high", -1: "drive_low", 0: "hi_z"}


def strand(name):
    n = str(name).strip().lower()
    if n == "mce":
        raise ValueError("bare MCE refused: qualify temporals|actives")
    if n.startswith("mce:"):
        n = n[4:]
    if n not in STRANDS:
        raise ValueError(f"unknown MCE strand {name!r}")
    return n


def pore(link):
    """6-vote AND. Deny = link not planned, reason named."""
    votes = {}
    b = BOARDS.get(link.get("board"), {})
    rail = RAILS.get(link.get("rail"), {})
    votes["board_known"] = bool(b)
    votes["rail_known"] = bool(rail)
    try:
        votes["strand_ok"] = strand(link.get("strand", "")) == \
            rail.get("strand")
    except ValueError:
        votes["strand_ok"] = False
    peer_mv = int(link.get("peer_mv", b.get("logic_mv", 0)))
    shift = bool(link.get("level_shift"))
    votes["level_ok"] = shift or peer_mv <= b.get("logic_mv", 0)
    votes["gnd_ok"] = (not rail.get("gnd")) or bool(link.get("gnd"))
    votes["sim_only"] = not link.get("actuate")
    ok = all(votes.values())
    return {"ok": ok, "votes": votes,
            "deny": sorted(k for k, v in votes.items() if not v)}


def _conflicts(links):
    seen, out = {}, []
    for lk in links:
        r, bd = lk["rail"], lk["board"]
        key = None
        if r == "i2c":
            key = ("i2c_addr", bd, lk.get("addr"))
        elif r == "spi":
            key = ("spi_cs", bd, lk.get("cs"))
        elif r == "pwm":
            key = ("pwm_ch", bd, lk.get("ch"))
        elif r == "gpio":
            key = ("gpio_pin", bd, lk.get("pin"))
        if key and key[2] is not None:
            if key in seen:
                out.append({"kind": key[0], "board": bd,
                            "id": key[2], "a": seen[key],
                            "b": lk["name"]})
            else:
                seen[key] = lk["name"]
    bauds = {}
    for lk in links:
        if lk["rail"] == "uart" and lk.get("pair"):
            p = lk["pair"]
            if p in bauds and bauds[p] != lk.get("baud"):
                out.append({"kind": "uart_baud", "pair": p,
                            "a": bauds[p], "b": lk.get("baud")})
            bauds[p] = lk.get("baud")
    return out


def plan(links, envelope_mw=ENVELOPE_MW):
    """links: [{name,board,rail,strand,...}]. Deterministic.

    USB-C PD watts count at contract (mv*ma/1000) against the
    envelope. Over-envelope and conflicts reported, never
    trimmed. Denied links stay in the record with deny reasons.
    """
    rows, pd_mw = [], 0
    for lk in links:
        p = pore(lk)
        row = {"name": lk["name"], "board": lk["board"],
               "rail": lk["rail"], "strand": lk["strand"],
               "ok": p["ok"], "deny": p["deny"]}
        if lk["rail"] == "usbc":
            mv, ma = int(lk.get("pd_mv", 5000)), int(lk.get("pd_ma", 0))
            row["pd_ok"] = mv in PD_MV
            row["pd_mw"] = mv * ma // 1000
            if p["ok"] and row["pd_ok"]:
                pd_mw += row["pd_mw"]
        if lk["rail"] == "gpio":
            row["trit_state"] = TRIT_GPIO.get(int(lk.get("trit", 0)),
                                              "invalid")
            row["ok"] = row["ok"] and row["trit_state"] != "invalid"
        if lk["rail"] == "i2c":
            row["clock_ok"] = lk.get("clock_hz") in \
                RAILS["i2c"]["clocks_hz"]
            row["ok"] = row["ok"] and row["clock_ok"]
        if lk["rail"] == "uart":
            row["baud_ok"] = lk.get("baud") in RAILS["uart"]["bauds"]
            row["ok"] = row["ok"] and row["baud_ok"]
        rows.append(row)
    conf = _conflicts([lk for lk, r in zip(links, rows) if r["ok"]])
    rec = {"links": rows, "conflicts": conf, "pd_total_mw": pd_mw,
           "envelope_mw": envelope_mw,
           "within_envelope": pd_mw <= envelope_mw,
           "ok": all(r["ok"] for r in rows) and not conf
           and pd_mw <= envelope_mw,
           "wired": False, "flags": dict(FLAGS)}
    rec["close"] = close(rec)
    return rec


def close(rec):
    body = {k: v for k, v in rec.items() if k != "close"}
    raw = json.dumps(body, sort_keys=True,
                     separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()[:16]


def verify(rec):
    return rec.get("close") == close(rec)


DEMO = [
    {"name": "mpu6050", "board": "pi5", "rail": "i2c",
     "strand": "mce:temporals", "addr": 0x68, "clock_hz": 400000,
     "gnd": True},
    {"name": "servo", "board": "pico", "rail": "pwm",
     "strand": "temporals", "ch": 0, "gnd": True},
    {"name": "console", "board": "esp32", "rail": "uart",
     "strand": "temporals", "baud": 115200, "pair": "dbg",
     "gnd": True},
    {"name": "flash", "board": "teensy41", "rail": "spi",
     "strand": "temporals", "cs": 10, "gnd": True},
    {"name": "relay", "board": "pi5", "rail": "gpio",
     "strand": "actives", "pin": 17, "trit": 0, "gnd": True},
    {"name": "power", "board": "pi5", "rail": "usbc",
     "strand": "actives", "pd_mv": 5000, "pd_ma": 5000},
]

if __name__ == "__main__":
    print(json.dumps(plan(DEMO), indent=1, sort_keys=True))
