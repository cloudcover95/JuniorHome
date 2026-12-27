# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""ports.brain: MemSys MSIS palace, Obsidian close-ledger, and 4B ternary brain harness."""

# Additive: when ports/ precedes the repo root on sys.path, a bare `import brain`
# (or `import brain.<mod>`) lands here instead of repo-root brain/. Bind
# sys.modules["brain"] to repo-root brain/ through the stdlib-only
# kernel/_brain_guard.py shim (never ports.osai.mce), then skip the rest of this
# ports/brain body so the palace package is not initialized under the bare name
# and repo-root brain/ is executed exactly once. The import machinery returns
# sys.modules["brain"], i.e. repo-root brain/. `import ports.brain` is unaffected.
if __name__ == "brain":
    import sys as _sys
    from pathlib import Path as _Path

    _repo_root = str(_Path(__file__).resolve().parents[2])
    if _repo_root not in _sys.path:
        _sys.path.append(_repo_root)
    from kernel._brain_guard import _ensure_top_level_brain as _guard

    _guard()

    def _skip_ports_brain_body() -> None:
        # Jump this module frame to its final landing-pad line so the palace
        # imports below do not run for the bare `brain` name.
        _frame = _sys._getframe(1)
        _last = max(_l for _, _, _l in _frame.f_code.co_lines() if _l)
        _prev = _sys.gettrace()

        def _trace(_f, _event, _arg):
            if _f is _frame and _event == "line":
                _f.f_lineno = _last
                _f.f_trace = _prev
                _sys.settrace(_prev)
                return None
            return _trace

        _frame.f_trace = _trace
        _sys.settrace(_trace)

    _skip_ports_brain_body()
    del _skip_ports_brain_body, _sys, _Path, _repo_root, _guard

from . import brain_4b, memsys_palace, obsidian_ledger

__protocol__ = "goldend-osai-omega/1"
__all__ = ["__protocol__", "memsys_palace", "obsidian_ledger", "brain_4b"]

# Bare-import landing pad (see top of file): reached only by the skip above; no-op.
None
