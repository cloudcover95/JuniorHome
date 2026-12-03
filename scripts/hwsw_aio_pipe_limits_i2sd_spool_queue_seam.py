#!/usr/bin/env python3
"""Hardware-to-software seam emulator: fs.aio-max-nr / fs.pipe-max-size -> i2sd receipt pipe and spool queue plan.

Roadmap item
  JuniorHome docs/ROADMAP.md item 3, "i2sd userspace" (127.0.0.1:8767, no
  docker.sock). The seam decides, from two kernel I/O-queue limits alone,
  how the i2sd overlay may size its worker pipes and async spool queue:
  "admit" (full plan), "soft" (smaller queue depth or default pipe size,
  flagged), or "hold" (change nothing, report). SBC boards (JuniorOS T4)
  get 2 workers at queue depth 8; SFF hosts (JuniorHome T0) get 4 workers
  at queue depth 32. Not ROADMAP item 1 (T13, overnight owns it). Not item
  5 (ue5_launch stays False).

What it emulates
  In-memory fixtures shaped like /proc/sys/fs/{aio-max-nr,aio-nr,
  pipe-max-size,pipe-user-pages-soft}. Rules, in order:
  1. Bind must be exactly 127.0.0.1:8767; anything else rejects the row.
  2. Any field unparsed or negative -> "hold".
  3. aio need = workers * depth. free = aio-max-nr - aio-nr. If free >=
     need: full depth. Else if free >= need/2: halve the depth -> "soft"
     (flag aio_depth_halved). Else -> "hold" (flag aio_exhausted).
  4. Pipe plan: 64 KiB receipt pipe per worker (16 pages), two pipes per
     worker. If pipe-max-size < 65536 -> use 4096-byte pipes, "soft" (flag
     pipe_default_size). pipe-user-pages-soft of 0 means unlimited; a
     non-zero value below the plan's page count also gives "soft" (flag
     pipe_pages_capped).
  5. Otherwise "admit". Each row packs its decision and three check states
     as real 2-bit trit codes (0/1/2, four per byte, I2_S order: first code
     in the low bits); rows chain with close rule sha256(prev || pack ||
     text)[:16] at rate 0.05.

What it does not touch
  No real /proc or /sys reads, no sysctl writes, no io_setup, no pipe or
  fcntl calls, no sockets (binds are strings; nothing listens or
  connects), no docker.sock, no device opened, no model pull, no GGUF, no
  network fetch, no subprocess. It does not import or re-run any team file
  or any earlier hwsw_* seam. Rows go to a tempfile removed after the run.
  Flags: mint, socket, layer_one, fetch, ue5_launch all False.
  JuniorSolana and the profile repo are untouched.

How to run
  python3 scripts/hwsw_aio_pipe_limits_i2sd_spool_queue_seam.py        # self-test, JSON, exit 0 on pass
  python3 scripts/hwsw_aio_pipe_limits_i2sd_spool_queue_seam.py demo   # one line per fixture row
  Needs only Python 3.8+ stdlib.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile

RATE = 0.05
BIND = "127.0.0.1:8767"
FLAGS = {"mint": False, "socket": False, "layer_one": False, "fetch": False, "ue5_launch": False}
PLAN = {"SBC": (2, 8), "SFF": (4, 32)}  # (workers, queue depth)
PIPE_BYTES = 65536
PIPE_PAGES = PIPE_BYTES // 4096
DECISION_CODE = {"hold": 0, "soft": 1, "admit": 2}
CHECK_FAIL, CHECK_SKIP, CHECK_PASS = 0, 1, 2


def close(prev: str, pack: bytes, text: str) -> str:
    return hashlib.sha256(prev.encode("utf-8") + pack + text.encode("utf-8")).hexdigest()[:16]


def pack_trits(codes):
    out = bytearray()
    for i in range(0, len(codes), 4):
        b = 0
        for j, c in enumerate(codes[i:i + 4]):
            if c not in (0, 1, 2):
                raise ValueError("trit code out of range")
            b |= c << (2 * j)
        out.append(b)
    return bytes(out)


def unpack_trits(data, n):
    return [(data[k // 4] >> (2 * (k % 4))) & 3 for k in range(n)]


def _int(v):
    try:
        n = int(str(v).strip())
        return n if n >= 0 else None
    except (TypeError, ValueError):
        return None


def decide(fx):
    """Return (decision, checks[bind, aio, pipe], flags, depth, pipe_bytes)."""
    if fx.get("bind") != BIND:
        return "reject", [CHECK_FAIL, CHECK_SKIP, CHECK_SKIP], ["bad_bind"], None, None
    workers, depth = PLAN[fx["cls"]]
    mx, used = _int(fx.get("aio_max_nr")), _int(fx.get("aio_nr"))
    pmax, pages = _int(fx.get("pipe_max_size")), _int(fx.get("pipe_user_pages_soft"))
    if None in (mx, used, pmax, pages):
        return "hold", [CHECK_PASS, CHECK_FAIL, CHECK_SKIP], ["unparsed"], None, None
    flags, soft = [], False
    need = workers * depth
    free = max(mx - used, 0)
    if free < need:
        if free >= need // 2:
            depth //= 2
            soft = True
            flags.append("aio_depth_halved")
        else:
            return "hold", [CHECK_PASS, CHECK_FAIL, CHECK_SKIP], ["aio_exhausted"], None, None
    pipe = PIPE_BYTES
    if pmax < PIPE_BYTES:
        pipe, soft = 4096, True
        flags.append("pipe_default_size")
    plan_pages = workers * 2 * (pipe // 4096)
    pipe_ok = True
    if pages != 0 and pages < plan_pages:
        soft, pipe_ok = True, False
        flags.append("pipe_pages_capped")
    checks = [CHECK_PASS, CHECK_PASS, CHECK_PASS if pipe_ok and pipe == PIPE_BYTES else CHECK_FAIL]
    return ("soft" if soft else "admit"), checks, flags, depth, pipe


def _fx(cls="SFF", bind=BIND, mx="65536", used="0", pmax="1048576", pages="16384"):
    return {"cls": cls, "bind": bind, "aio_max_nr": mx, "aio_nr": used,
            "pipe_max_size": pmax, "pipe_user_pages_soft": pages}


FIXTURES = [
    ("sff_default_admit", _fx(), "admit", 32),
    ("sbc_default_admit", _fx(cls="SBC"), "admit", 8),
    ("sff_unlimited_pages_admit", _fx(pages="0"), "admit", 32),
    ("sff_aio_busy_halved_soft", _fx(mx="1000", used="900"), "soft", 16),
    ("sff_aio_exhausted_hold", _fx(mx="1000", used="990"), "hold", None),
    ("sbc_aio_exact_fit_admit", _fx(cls="SBC", mx="16", used="0"), "admit", 8),
    ("sbc_small_pipe_max_soft", _fx(cls="SBC", pmax="4096"), "soft", 8),
    ("sff_pages_capped_soft", _fx(pages="8"), "soft", 32),
    ("sff_unparsed_hold", _fx(mx="abc"), "hold", None),
    ("sff_negative_hold", _fx(used="-1"), "hold", None),
    ("wildcard_bind_reject", _fx(bind="0.0.0.0:8767"), "reject", None),
    ("wrong_port_reject", _fx(cls="SBC", bind="127.0.0.1:8765"), "reject", None),
]


def run_rows():
    rows, prev = [], "0" * 16
    for name, fx, _want, _d in FIXTURES:
        dec, checks, flags, depth, pipe = decide(fx)
        codes = [DECISION_CODE.get(dec, 0)] + checks
        pack = pack_trits(codes)
        text = json.dumps({"row": name, "cls": fx["cls"], "decision": dec, "flags": flags,
                           "depth": depth, "pipe_bytes": pipe, "rate": RATE}, sort_keys=True)
        prev = close(prev, pack, text)
        rows.append({"row": name, "decision": dec, "codes": codes, "pack": pack.hex(),
                     "flags": flags, "depth": depth, "pipe_bytes": pipe, "close": prev})
    return rows, prev


def self_test():
    failures = []
    rows, tip = run_rows()
    for (name, _fx_, want, want_d), r in zip(FIXTURES, rows):
        if r["decision"] != want:
            failures.append(f"{name}: decision {r['decision']} != {want}")
        if want_d is not None and r["depth"] != want_d:
            failures.append(f"{name}: depth {r['depth']} != {want_d}")
        if unpack_trits(bytes.fromhex(r["pack"]), len(r["codes"])) != r["codes"]:
            failures.append(f"{name}: trit pack round-trip failed")
        if r["decision"] == "reject" and "bad_bind" not in r["flags"]:
            failures.append(f"{name}: reject without bad_bind")
    _, tip2 = run_rows()
    if tip2 != tip:
        failures.append("close chain not deterministic")
    if any(FLAGS.values()):
        failures.append("a guard flag is True")
    fd, path = tempfile.mkstemp(prefix="hwsw_aio_pipe_", suffix=".jsonl")
    try:
        with os.fdopen(fd, "w") as fh:
            for r in rows:
                fh.write(json.dumps(r, sort_keys=True) + "\n")
        with open(path) as fh:
            if sum(1 for _ in fh) != len(rows):
                failures.append("tempfile row count mismatch")
    finally:
        os.remove(path)
    return {"seam": "aio+pipe limits->i2sd", "bind": BIND, "rate": RATE, "flags": FLAGS,
            "rows": len(rows), "tip_close": tip, "pass": not failures, "failures": failures}


def main(argv):
    if len(argv) > 1 and argv[1] == "demo":
        rows, _ = run_rows()
        for r in rows:
            print(f"{r['row']:<28} {r['decision']:<6} depth={r['depth']} pipe={r['pipe_bytes']} "
                  f"pack={r['pack']} flags={','.join(r['flags']) or '-'} close={r['close']}")
        return 0
    out = self_test()
    print(json.dumps(out, sort_keys=True))
    return 0 if out["pass"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
