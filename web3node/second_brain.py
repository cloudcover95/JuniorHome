"""Second brain. Six ports. Gaia asks. OSai routes. No model pull."""
PORTS = ("JuniorLLM", "AGI_SDK", "JuniorOSai", "JuniorOS", "web3node", "obsidian")
def note(text, who="gaia"):
    raw = (text or "x")[:64]
    gamma = sum(ord(c) % 3 for c in raw) / len(raw)
    return {"who": who, "ports": list(PORTS), "n": len(raw), "gamma": round(gamma, 3),
            "vault": "obsidian", "synced": False, "admit": False,
            "ram_engine": False, "model_pull": False}


def write_note(vault, text, name=None):
    """Write a markdown note into the vault folder and return its path.

    Protocol: goldend-osai-omega/1. web3node modules (adapters, dist_pipe, fuse_kernel, handheld_iot,
    int4_store, junioros_feature, local_voice, music_prod, robot_stack, tda_kit,
    trit_ir, trit_ticket, tritpack, voice_face) call write_note(vault_dir, markdown).
    The file name comes from the note's first heading, plus a short content hash.
    """
    import hashlib
    import re
    from pathlib import Path
    vault = Path(vault)
    vault.mkdir(parents=True, exist_ok=True)
    body = "" if text is None else str(text)
    if name is None:
        first = next((ln for ln in body.splitlines() if ln.strip()), "note")
        slug = re.sub(r"[^a-z0-9]+", "-", first.lstrip("#").strip().lower()).strip("-")[:48] or "note"
        name = slug + "-" + hashlib.sha256(body.encode("utf-8")).hexdigest()[:8] + ".md"
    path = vault / name
    path.write_text(body, encoding="utf-8")
    return path
