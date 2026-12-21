#!/usr/bin/env python3
"""Session phase check.
Protocol: goldend-osai-omega/1
"""
from __future__ import annotations

from kernel.session.manifest import manifest


def main() -> int:
    m = manifest()
    assert m["session"] == "JuniorHome"
    assert m["os_image"] is False
    assert m["model_pull"] is False
    assert m["paper_default"] is True
    assert set(m["runtimes"]) == {"vault", "media", "notes", "stock", "cad", "os"}
    print("session_phase_check: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
