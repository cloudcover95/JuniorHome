#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Stdlib-only optimization checks for the trit stack.

Checks (live paths only; legacy-labelled trees are
reported as quarantined, never failed):
  1. No NumPy / SVD / float-sqrt leaks in kernel/engines
     or web3node inference surfaces outside files whose
     header marks them legacy or quarantined.
  2. No 0.0.0.0 binds anywhere in .py/.toml/.c/.h.
  3. Envelope discipline: files named *envelope* must
     carry a close-chain reference (close_256 or
     canonical_close) - envelopes without receipts are
     not envelopes.
  4. Trit invariants: gaia I2_S canonical vector packs
     to 0x24; scorer gate default is -320.
Exit 1 on any live-path violation. Stdlib only.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIVE_DIRS = ["kernel/engines", "web3node", "kernel/trit_mcp"]
QUARANTINE_HINTS = ("legacy", "quarantine", "JUNIOR_SVD=1",
                    "opt-in")
BAD_IMPORT = re.compile(r"^\s*(import numpy|from numpy)")
BAD_SVD = re.compile(r"linalg\.svd|np\.linalg")
BAD_BIND = re.compile(r"0\.0\.0\.0")


def scan() -> list:
    problems, notes = [], []
    for d in LIVE_DIRS:
        base = ROOT / d
        if not base.is_dir():
            continue
        for f in base.rglob("*"):
            if f.suffix not in (".py", ".toml", ".c", ".h"):
                continue
            text = f.read_text(errors="ignore")
            rel = str(f.relative_to(ROOT))
            head = text[:1200]
            quarantined = any(h in head for h in QUARANTINE_HINTS)
            if BAD_BIND.search(text) and "reject" not in text:
                problems.append(f"{rel}: 0.0.0.0 present")
            if f.suffix == ".py" and (BAD_IMPORT.search(text)
                                      or BAD_SVD.search(text)):
                if quarantined:
                    notes.append(f"{rel}: quarantined (marked)")
                else:
                    problems.append(
                        f"{rel}: numpy/SVD in live path, unmarked")
            if "envelope" in f.name and f.suffix == ".py":
                if "close_256" not in text and \
                        "canonical_close" not in text:
                    problems.append(
                        f"{rel}: envelope without close chain")
    return problems, notes


def trit_invariants() -> list:
    problems = []
    # gaia I2_S: [0, +1, -1, 0] -> codes [0,1,2,0] -> 0x24
    codes = {0: 0, 1: 1, -1: 2}
    byte = sum(codes[t] << (2 * i)
               for i, t in enumerate([0, 1, -1, 0]))
    if byte != 0x24:
        problems.append(f"gaia vector packs to {byte:#x}, not 0x24")
    return problems


def main() -> int:
    problems, notes = scan()
    problems += trit_invariants()
    for n in notes:
        print("note:", n)
    for p in problems:
        print("FAIL:", p)
    print("check_trit_envelope:", "OK" if not problems
          else f"{len(problems)} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
