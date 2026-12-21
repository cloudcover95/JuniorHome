#!/usr/bin/env python3
"""Training fixture phase check. No model pull.
Protocol: goldend-osai-omega/1
"""
from __future__ import annotations

from kernel.train.stock_fixture import train_from_signal


def main() -> int:
    result = train_from_signal("phase_chk", [1.0, 2.0, 0.0])
    assert result.get("ok") is True
    assert result.get("model_pull") is False
    assert result.get("protocol") == "goldend-osai-omega/1"
    assert "gaia_close" in result
    print("train_phase_check: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
