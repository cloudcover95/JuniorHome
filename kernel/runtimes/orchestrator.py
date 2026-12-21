#!/usr/bin/env python3
"""Aggregate the six Home runtimes into one local session report.
Protocol: goldend-osai-omega/1
"""
from __future__ import annotations

from kernel.runtimes import cad, media, notes, os as os_rt, stock, vault


def session() -> dict:
    rows = [
        vault.status(),
        media.status(),
        notes.status(),
        stock.status(),
        cad.status(),
        os_rt.status(),
    ]
    return {
        "type": "home_session",
        "runtimes": rows,
        "paper_default": True,
        "model_pull": False,
        "broker": False,
        "hid_on_equity": False,
        "protocol": "goldend-osai-omega/1",
    }


if __name__ == "__main__":
    import json
    print(json.dumps(session(), indent=2))
