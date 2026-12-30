# SPDX-License-Identifier: MIT
"""Release codification audit (gemipacker116, reconciled vs registry28).

Fixes vs RTF v2 draft: JuniorSolana slot25 archived-do-not-build is a
registry member, not an error; wildcard-bind scan covers the whole tree
(not only src/); FrameForge slot23 pin:gated is the expected state, not
a boolean; missing expected repo fails; close_256 is over repo-relative
content only (no absolute workspace path -> deterministic).
Goldend rate0.05 loopback127.0.0.1 flags mint/socket/fetch/model_pull/
ue5_launch/ml_kem=false, trit only, no SVD. Read-only; apply=False.
"""
from __future__ import annotations
import hashlib, json, re
from pathlib import Path
from .engine import pack_i2s, pack_base243, unpack_base243, score

PROTOCOL = "goldend-osai-omega/1"
REGISTRY28 = {"slots": 28, "pin_live": 22, "juniorland": 26,
              "juniorsea": 27, "goldend": 28, "frameforge": 23,
              "frameforge_pin": "pin:gated", "agi_sdk": 15,
              "juniorsolana": 25, "juniorsolana_pin": "archived-do-not-build",
              "composite": "JuniorLandSea slot=None pin:probe-only"}
FORBIDDEN_DIRS = ("01_Legal", "02_Assets")
FORBIDDEN_EXTS = (".so", ".dylib", ".dll", ".parquet", ".gguf", ".pem", ".key")
_WILDCARD = re.compile(r"""['"]0\.0\.0\.0['"]""")
_NEG = ("reject", "not ", "!=", "assert", "forbidden", "never", "wildcard")


def wire_self_check():
    vec = [0, 1, -1, 0]
    sc = score([1, -1, 0], [-1, 1, 0])
    ok = (pack_i2s(vec, "gaia").hex() == "24"
          and pack_i2s(vec, "ms").hex() == "49"
          and unpack_base243(pack_base243(vec * 2), 8) == vec * 2
          and sc["ham_l1"] == 4 and sc["ham_pos"] == 2
          and sc["key"] == 11 * sc["dot"] - 9 * 4)
    return {"ok": ok, "gaia_hex": "24", "ms_labelled_hex": "49",
            "base243_msb": True, "ham_l1": sc["ham_l1"],
            "ham_pos_legacy": sc["ham_pos"], "gate": -320}


def audit_tree(root):
    root = Path(root)
    if not root.is_dir():
        return {"repo": root.name, "present": False, "ok": False,
                "errors": ["missing_checkout"], "warnings": []}
    errors, warnings = [], []
    for bad in FORBIDDEN_DIRS:
        if (root / bad).exists():
            errors.append(f"forbidden_dir_present:{bad}")
    for p in sorted(root.rglob("*")):
        if any(x in p.parts for x in (".git", ".venv", "__pycache__")):
            continue
        if not p.is_file():
            continue
        rel = str(p.relative_to(root))
        if p.suffix.lower() in FORBIDDEN_EXTS:
            errors.append(f"forbidden_binary_in_tree:{rel}")
        if p.suffix == ".py" and "test" not in p.name:
            for i, line in enumerate(
                    p.read_text(errors="ignore").splitlines(), 1):
                if _WILDCARD.search(line) and not any(
                        t in line.lower() for t in _NEG):
                    errors.append(f"wildcard_bind:{rel}:{i}")
    return {"repo": root.name, "present": True, "ok": not errors,
            "errors": errors, "warnings": warnings}


def audit_workspace(root, expected=("JuniorHome", "goldend")):
    root = Path(root)
    wire = wire_self_check()
    repos = [audit_tree(root / r) for r in expected]
    payload = {"protocol": PROTOCOL, "registry28": REGISTRY28,
               "wire": wire, "repos": repos,
               "ok": wire["ok"] and all(r["ok"] for r in repos),
               "apply": False, "watts_measured": False}
    digest = hashlib.sha256(json.dumps(
        payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    payload["close_256"] = digest
    payload["close"] = digest[:16]  # display alias only
    return payload
