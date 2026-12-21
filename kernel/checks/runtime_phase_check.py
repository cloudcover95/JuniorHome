#!/usr/bin/env python3
"""Combined runtime phase check.
Protocol: goldend-osai-omega/1
"""
from __future__ import annotations

from kernel.runtimes import cad, media, notes, os as os_rt, stock, vault
from kernel.runtimes.index import RUNTIMES


def main() -> int:
    mods = {
        "vault": vault.status(),
        "media": media.status(),
        "notes": notes.status(),
        "stock": stock.status(),
        "cad": cad.status(),
        "os": os_rt.status(),
    }
    assert set(mods) == set(RUNTIMES)
    for name, row in mods.items():
        assert row["runtime"] == name
        assert row["model_pull"] is False
        assert row["protocol"] == "goldend-osai-omega/1"
    assert mods["stock"]["paper"] is True
    assert mods["stock"]["broker"] is False
    assert mods["os"]["hid_on_equity"] is False
    print("runtime_phase_check: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
