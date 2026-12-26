# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""JuniorHome OS Desktop / UI Terraforming Server entrypoint (127.0.0.1 only).

Delegates cleanly to the stdlib loopback server in kernel.ui.desktop_server so the
restored April 18 UI runs with zero FastAPI/CDN requirements on Linux 6.18 and M4 Air.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kernel.ui.desktop_server import HOST, DEFAULT_PORT, main  # noqa: E402,F401

if __name__ == "__main__":
    raise SystemExit(main())
