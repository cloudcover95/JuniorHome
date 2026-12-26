#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""JuniorHome Multi-Backend DataLakeManager (JSONL + SQLite WAL; Zero Parquet).

Eliminates the legacy `pyarrow.parquet` hard dependency in compliance with
`juniorcloud-stack.md` ("Never use Parquet or 02_Assets as JuniorHome storage").
Legacy `default_backend="parquet"` callers are transparently routed to `"jsonl"`.
"""
from __future__ import annotations

import json
import re
import sqlite3
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

_SAFE_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")


def _check_ident(name: str) -> str:
    if not _SAFE_IDENT.match(name):
        raise ValueError(f"Unsafe table/column identifier rejected: {name!r}")
    return name


class DataLakeManager:
    """Stdlib JSONL + SQLite WAL structured/knowledge store for JuniorHome."""

    def __init__(self, base_path: str | Path, default_backend: str = "jsonl") -> None:
        self.base_path = Path(base_path)
        self.base_path.mkdir(parents=True, exist_ok=True)
        req = (default_backend or "jsonl").strip().lower()
        self.legacy_parquet_redirected = req == "parquet"
        self.default_backend = "jsonl" if req == "parquet" else req
        self.sqlite_conn: Optional[sqlite3.Connection] = None

    def _normalize_backend(self, backend: Optional[str]) -> str:
        b = (backend or self.default_backend).strip().lower()
        if b == "parquet":
            self.legacy_parquet_redirected = True
            return "jsonl"
        if b not in ("jsonl", "sqlite"):
            raise ValueError(f"Unsupported JuniorHome backend: {b}")
        return b

    def _get_jsonl_path(self, table_name: str) -> Path:
        return self.base_path / f"{_check_ident(table_name)}.jsonl"

    def _conn(self) -> sqlite3.Connection:
        if self.sqlite_conn is None:
            self.sqlite_conn = sqlite3.connect(str(self.base_path / "datalake.db"))
            self.sqlite_conn.execute("PRAGMA journal_mode=WAL")
        return self.sqlite_conn

    def write(self, table_name: str, data: List[Dict[str, Any]], backend: Optional[str] = None) -> Path:
        eff = self._normalize_backend(backend)
        tname = _check_ident(table_name)
        if not data:
            return self._get_jsonl_path(tname)

        if eff == "jsonl":
            p = self._get_jsonl_path(tname)
            with p.open("a", encoding="utf-8") as fh:
                for row in data:
                    fh.write(json.dumps(row, sort_keys=True) + "\n")
            return p

        conn = self._conn()
        cols = [_check_ident(str(k)) for k in data[0].keys()]
        placeholders = ", ".join(["?"] * len(cols))
        conn.execute(f"CREATE TABLE IF NOT EXISTS {tname} ({', '.join(cols)})")
        conn.executemany(
            f"INSERT INTO {tname} ({', '.join(cols)}) VALUES ({placeholders})",
            [tuple(d.get(c) for c in cols) for d in data],
        )
        conn.commit()
        return self.base_path / "datalake.db"

    def read(self, table_name: str, backend: Optional[str] = None) -> Optional[List[Dict[str, Any]]]:
        eff = self._normalize_backend(backend)
        tname = _check_ident(table_name)
        if eff == "jsonl":
            p = self._get_jsonl_path(tname)
            if not p.is_file():
                return None
            return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]

        conn = self._conn()
        try:
            cur = conn.execute(f"SELECT * FROM {tname}")
            cols = [d[0] for d in cur.description]
            return [dict(zip(cols, row)) for row in cur.fetchall()]
        except sqlite3.OperationalError:
            return []

    def list_tables(self) -> List[str]:
        tables = [f.stem for f in self.base_path.glob("*.jsonl")]
        if (self.base_path / "datalake.db").is_file():
            cur = self._conn().execute("SELECT name FROM sqlite_master WHERE type='table'")
            tables.extend(row[0] for row in cur.fetchall())
        return sorted(set(tables))

    def close(self) -> None:
        if self.sqlite_conn is not None:
            self.sqlite_conn.close()
            self.sqlite_conn = None


def selftest() -> Dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        mgr = DataLakeManager(td, default_backend="parquet")
        assert mgr.default_backend == "jsonl" and mgr.legacy_parquet_redirected is True
        mgr.write("mesh_notes", [{"id": "n1", "trit": 1}], backend="parquet")
        mgr.write("sql_notes", [{"id": "s1", "trit": -1}], backend="sqlite")
        assert mgr.read("mesh_notes") == [{"id": "n1", "trit": 1}]
        assert mgr.read("sql_notes", backend="sqlite") == [{"id": "s1", "trit": -1}]
        assert mgr.list_tables() == ["mesh_notes", "sql_notes"]
        assert not list(Path(td).glob("*.parquet"))
        mgr.close()
    return {"protocol": "goldend-osai-omega/1", "selftest": "PASS", "parquet": False, "tables": 2}


if __name__ == "__main__":
    print(json.dumps(selftest(), indent=2))
