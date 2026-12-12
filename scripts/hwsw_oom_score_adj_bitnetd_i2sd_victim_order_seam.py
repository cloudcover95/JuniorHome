#!/usr/bin/env python3
"""Hardware-to-software seam emulator: kernel OOM-killer knobs -> bitnetd / i2sd victim-order admit.

Roadmap item
  JuniorHome docs/ROADMAP.md #3 "i2sd userspace -- 127.0.0.1:8767" together
  with JuniorLLM docs/BETA_TO_OS.md JuniorOS overlay (bitnetd.service on
  127.0.0.1:8765). Seam: when RAM runs out on an SBC (JuniorOS T4) or SFF
  host (JuniorHome T0), which service does the kernel kill first. The
  overlay wants bitnetd (large, restartable) to die before i2sd (small
  userspace spool and receipt writer). It is not T13 (overnight build), and
  it does not re-run the memory, cgroup memory.high, overcommit, zram,
  PSI, or capability seams already in scripts/.

What it emulates
  A fixture is {name, bitnetd, i2sd}; each unit is {bind, oom_score_adj,
  oom_group}. bind is a "host:port" string, oom_score_adj the integer a
  unit would show in /proc/<pid>/oom_score_adj or OOMScoreAdjust=, and
  oom_group the 0/1 of cgroup memory.oom.group. Values are literals in this
  file. Nothing is read from /proc, /sys, or systemd.
  Stages, in order:
  1. bind: bitnetd must be 127.0.0.1:8765 and i2sd 127.0.0.1:8767, else
     reject (bind_not_loopback_contract).
  2. range: oom_score_adj must be an int in -1000..1000, else reject
     (adj_out_of_range). A negative value or -1000 (never kill) needs
     CAP_SYS_RESOURCE, so reject (negative_adj_needs_cap).
  3. order: bitnetd adj must be >= 200 and i2sd adj <= 100 and strictly
     below bitnetd; a flat or inverted order holds (victim_order_unsafe).
  4. group: bitnetd oom_group must be 1 so workers sharing the mmapped
     weights die together; 0 holds (bitnetd_group_not_atomic). i2sd
     oom_group must be 0 so one worker loss does not take the spool down;
     1 holds (i2sd_group_too_wide).
  Verdict: reject if any reject; else hold if any hold; else admit.
  live stays False. Rows chain with close rule sha256(prev || pack ||
  text)[:16] at rate 0.05. pack is 2-bit trit codes (0 hold, 1 admit,
  2 reject), four per byte, low bits first: one code per stage then the
  verdict.

What it does not touch
  No /proc, /sys, systemd, socket, device, or network. No model, no GGUF.
  Does not import or run any other scripts/ file. Rows go to a tempfile
  removed after the run. Standard library only. Flags: mint, socket,
  layer_one, fetch, ue5_launch all False.

How to run
  python3 scripts/hwsw_oom_score_adj_bitnetd_i2sd_victim_order_seam.py        # self-test, prints JSON
  python3 scripts/hwsw_oom_score_adj_bitnetd_i2sd_victim_order_seam.py demo   # emulated rows
"""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile

RATE = 0.05
GENESIS = "0" * 16
BIND = {"bitnetd": "127.0.0.1:8765", "i2sd": "127.0.0.1:8767"}
STAGES = ("bind", "range", "order", "group")
CODE = {"hold": 0, "admit": 1, "reject": 2}
FLAGS = {"mint": False, "socket": False, "layer_one": False, "fetch": False, "ue5_launch": False}


def close(prev: str, pack: bytes, text: str) -> str:
    return hashlib.sha256(prev.encode("utf-8") + pack + text.encode("utf-8")).hexdigest()[:16]


def pack_codes(codes: list) -> bytes:
    out = bytearray((len(codes) + 3) // 4)
    for i, c in enumerate(codes):
        out[i // 4] |= CODE[c] << (2 * (i % 4))
    return bytes(out)


def evaluate(fx: dict) -> dict:
    st, why = {}, []
    units = {"bitnetd": fx["bitnetd"], "i2sd": fx["i2sd"]}
    st["bind"] = "admit"
    for n, u in units.items():
        if u.get("bind") != BIND[n]:
            st["bind"] = "reject"
            why.append("bind_not_loopback_contract")
            break
    st["range"] = "admit"
    for u in units.values():
        a = u.get("oom_score_adj")
        if not isinstance(a, int) or isinstance(a, bool) or not -1000 <= a <= 1000:
            st["range"] = "reject"
            why.append("adj_out_of_range")
            break
        if a < 0:
            st["range"] = "reject"
            why.append("negative_adj_needs_cap")
            break
    if st["range"] == "reject":
        st["order"] = st["group"] = "hold"
    else:
        b, i = units["bitnetd"]["oom_score_adj"], units["i2sd"]["oom_score_adj"]
        st["order"] = "admit" if (b >= 200 and i <= 100 and i < b) else "hold"
        if st["order"] == "hold":
            why.append("victim_order_unsafe")
        st["group"] = "admit"
        if units["bitnetd"].get("oom_group") != 1:
            st["group"] = "hold"
            why.append("bitnetd_group_not_atomic")
        if units["i2sd"].get("oom_group") != 0:
            st["group"] = "hold"
            why.append("i2sd_group_too_wide")
    vals = [st[s] for s in STAGES]
    v = "reject" if "reject" in vals else ("hold" if "hold" in vals else "admit")
    return {"verdict": v, "why": why, "stages": st}


def row(prev: str, fx: dict) -> dict:
    r = evaluate(fx)
    codes = [r["stages"][s] for s in STAGES] + [r["verdict"]]
    text = json.dumps({"name": fx["name"], "verdict": r["verdict"], "why": r["why"], "rate": RATE}, sort_keys=True)
    pk = pack_codes(codes)
    r.update(name=fx["name"], pack=pk.hex(), prev=prev, close=close(prev, pk, text), live=False)
    return r


def mk(name, ba, bg, ia, ig, bb=BIND["bitnetd"], ib=BIND["i2sd"]):
    return {"name": name,
            "bitnetd": {"bind": bb, "oom_score_adj": ba, "oom_group": bg},
            "i2sd": {"bind": ib, "oom_score_adj": ia, "oom_group": ig}}


FIXTURES = [
    (mk("good", 500, 1, 0, 0), "admit"),
    (mk("edge_ok", 200, 1, 100, 0), "admit"),
    (mk("flat", 300, 1, 300, 0), "hold"),
    (mk("inverted", 0, 1, 300, 0), "hold"),
    (mk("bitnetd_group_off", 500, 0, 0, 0), "hold"),
    (mk("i2sd_group_on", 500, 1, 0, 1), "hold"),
    (mk("never_kill_i2sd", 500, 1, -1000, 0), "reject"),
    (mk("negative_bitnetd", -1, 1, 0, 0), "reject"),
    (mk("too_high", 1001, 1, 0, 0), "reject"),
    (mk("string_adj", "500", 1, 0, 0), "reject"),
    (mk("bool_adj", True, 1, 0, 0), "reject"),
    (mk("wildcard_bind", 500, 1, 0, 0, bb="0.0.0.0:8765"), "reject"),
    (mk("wrong_i2sd_port", 500, 1, 0, 0, ib="127.0.0.1:8765"), "reject"),
]


def run(fixtures) -> list:
    prev, rows = GENESIS, []
    for fx in fixtures:
        r = row(prev, fx)
        prev = r["close"]
        rows.append(r)
    return rows


def self_test() -> dict:
    rows = run([f for f, _ in FIXTURES])
    checks = [r["verdict"] == want for r, (_, want) in zip(rows, FIXTURES)]
    checks.append(rows == run([f for f, _ in FIXTURES]))  # deterministic
    checks.append(all(r["live"] is False for r in rows))
    checks.append(all(r["prev"] == p["close"] for p, r in zip(rows, rows[1:])))
    checks.append(rows[0]["pack"] == pack_codes(["admit"] * 5).hex())
    checks.append(rows[0]["close"] == close(GENESIS, pack_codes(["admit"] * 5), json.dumps(
        {"name": "good", "verdict": "admit", "why": [], "rate": RATE}, sort_keys=True)))
    with tempfile.TemporaryFile("w+") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
        fh.seek(0)
        checks.append(sum(1 for _ in fh) == len(rows))
    return {"passed": sum(checks), "total": len(checks), "ok": all(checks), "rate": RATE,
            "tip": rows[-1]["close"], "flags": FLAGS}


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "demo":
        for r in run([f for f, _ in FIXTURES]):
            print(json.dumps(r, sort_keys=True))
    else:
        res = self_test()
        print(json.dumps(res, sort_keys=True))
        sys.exit(0 if res["ok"] else 1)
