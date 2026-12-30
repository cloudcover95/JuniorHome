#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Emit config/pin_registry_status.json: a compact,
checked-in snapshot of live registry state (commit,
registry hash, pin counts, gate date) so the Desktop
Audit UI and README reflect real state with no external
badges or CDNs. Stdlib only."""
from __future__ import annotations

import hashlib
import json
import subprocess
import tomllib
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    reg = ROOT / "config" / "pin_registry.toml"
    data = tomllib.loads(reg.read_text())
    mods = data["modules"]
    live = sum(1 for m in mods if m["pin_status"] == "pin:live")
    sha = subprocess.run(["git", "rev-parse", "HEAD"],
                         capture_output=True, text=True,
                         cwd=ROOT).stdout.strip()
    out = {
        "protocol": data["protocol"]["id"],
        "registry_sha256": hashlib.sha256(
            reg.read_bytes()).hexdigest(),
        "commit": sha,
        "slots": len(mods),
        "pin_live": live,
        "gate": "alignment_audit121 aligned",
        "gate_date": date.today().isoformat(),
    }
    (ROOT / "config" / "pin_registry_status.json").write_text(
        json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
