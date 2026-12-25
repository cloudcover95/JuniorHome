"""corpus: local read-only corpus builder for in-house JuniorLLM training.

Protocol: goldend-osai-omega/1

Scans local vault findings, docs, and source files from JuniorHome and sibling repos.
Strictly excludes secrets, keys, .env files, binaries, venvs, and .git directories.
Never downloads anything.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

PROTOCOL = "goldend-osai-omega/1"

ALLOWED_EXTS = {
    ".md", ".txt", ".py", ".c", ".h", ".swift", ".rs",
    ".toml", ".yaml", ".yml", ".sh", ".cfg", ".ini", ".rst",
}
SKIP_DIRS = {
    ".git", "__pycache__", "node_modules", ".pytest_cache", ".mypy_cache",
    "build", "dist", "out", "target", "coverage", ".venv", "venv",
    "venv-full", "venv-frameforge", "venv-omega", ".cache", ".next",
}
SECRET_SUBSTRS = (
    ".env", "secret", "token", "credential", "password", "passwd",
    "private_key", "id_rsa", "id_ed25519", "apikey", "api_key",
    ".pem", ".p12", ".pfx", ".key", ".crt",
)
MAX_FILE_BYTES = 256 * 1024


def _is_secret_path(p: Path) -> bool:
    low = p.name.lower()
    if low.startswith(".env"):
        return True
    for s in SECRET_SUBSTRS:
        if s in low:
            return True
    return False


def collect_corpus(
    roots: list[tuple[str, Path]],
    out_dir: Path,
) -> dict:
    """Collect clean local text/code into out_dir/corpus.bin + manifest.json."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    corpus_path = out_dir / "corpus.bin"
    manifest_path = out_dir / "manifest.json"

    sources: dict[str, dict] = {}
    total_bytes = 0
    total_files = 0
    docs: list[bytes] = []

    for label, root in roots:
        root = Path(root)
        s_files = 0
        s_bytes = 0
        if not root.exists():
            sources[label] = {"root": str(root), "exists": False, "files": 0, "bytes": 0}
            continue
        if root.is_file():
            paths = [root]
        else:
            paths = []
            for dirpath, dirnames, filenames in os.walk(root):
                dirnames[:] = sorted(
                    d for d in dirnames
                    if d not in SKIP_DIRS and not d.startswith("venv") and not d.startswith(".")
                )
                for fn in sorted(filenames):
                    paths.append(Path(dirpath) / fn)

        for p in paths:
            if p.suffix.lower() not in ALLOWED_EXTS:
                continue
            if _is_secret_path(p):
                continue
            try:
                sz = p.stat().st_size
                if sz == 0 or sz > MAX_FILE_BYTES:
                    continue
                raw = p.read_bytes()
            except OSError:
                continue
            if b"\x00" in raw:
                continue
            rel = str(p.relative_to(root)) if root.is_dir() else p.name
            header = f"\n--- {label}/{rel} ---\n".encode("utf-8")
            doc = header + raw + b"\n"
            docs.append(doc)
            s_files += 1
            s_bytes += len(doc)
            total_files += 1
            total_bytes += len(doc)

        sources[label] = {"root": str(root), "exists": True, "files": s_files, "bytes": s_bytes}

    with corpus_path.open("wb") as fh:
        for d in docs:
            fh.write(d)

    manifest = {
        "protocol": PROTOCOL,
        "corpus_path": str(corpus_path),
        "total_files": total_files,
        "total_bytes": total_bytes,
        "sources": sources,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
