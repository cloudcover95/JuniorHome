#!/usr/bin/env python3
"""Phase-0 dialect identity fixture.
Protocol: goldend-osai-omega/1

Must always produce the same signature hashes.
"""
from __future__ import annotations

import json
from typing import Any

from kernel.dialects.ops import home_infer, trit_i2s_gemv, tritvec_search
from kernel.dialects.identity import same_identity

def run() -> dict[str, Any]:
    a = trit_i2s_gemv("fc1", 64, 128)
    b = trit_i2s_gemv("fc1", 64, 128)
    stable = same_identity(a["identity"], b["identity"])
    return {
        "phase": 0,
        "ok": stable,
        "sig": a["identity"]["sig"],
        "protocol": "goldend-osai-omega/1",
    }

if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
