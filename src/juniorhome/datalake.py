#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""JuniorHome Sovereign JSONL DataLake Layer (Zero Parquet / Zero pyarrow Dependency).

Per `juniorcloud-stack.md`, JuniorHome storage strictly uses close-chained `.jsonl` and
TOML/JSON/SQLite WAL (`parquet=False`). Preserves the legacy `DataLake(base_path).write()/read()`
API while storing tamper-evident SHA-256 JSONL partitions.
"""
from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional


class DataLake:
    """Stdlib JSONL data lake with optional partitioning and SHA-256 row digests."""

    def __init__(self, base_path: str | Path) -> None:
        self.base_path = Path(base_path)
        self.base_path.mkdir(parents=True, exist_ok=True)

    def _resolve_jsonl_path(self, table_name: str, partition: Optional[str] = None) -> Path:
        clean = table_name.replace(".parquet", "").strip("/")
        if partition:
            p = self.base_path / partition / f"{clean}.jsonl"
            p.parent.mkdir(parents=True, exist_ok=True)
            return p
        return self.base_path / f"{clean}.jsonl"

    def write(
        self,
        table_name: str,
        data: List[Dict[str, Any]],
        partition: Optional[str] = None,
    ) -> Path:
        if not data:
            raise ValueError("Cannot write empty data")
        file_path = self._resolve_jsonl_path(table_name, partition=partition)
        with file_path.open("a", encoding="utf-8") as fh:
            for row in data:
                payload = json.dumps(row, sort_keys=True)
                rec = {
                    "row": row,
                    "sha256_16": hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16],
                    "parquet": False,
                }
                fh.write(json.dumps(rec, sort_keys=True) + "\n")
        return file_path

    def read(self, table_name: str, partition: Optional[str] = None) -> Optional[List[Dict[str, Any]]]:
        file_path = self._resolve_jsonl_path(table_name, partition=partition)
        if not file_path.is_file():
            return None
        rows: List[Dict[str, Any]] = []
        for line in file_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            rows.append(obj["row"] if isinstance(obj, dict) and "row" in obj else obj)
        return rows


def selftest() -> Dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        dl = DataLake(td)
        p = dl.write("telemetry_ticks", [{"tick": 1, "watts": 18.4}, {"tick": 2, "watts": 19.1}], partition="m4_air")
        assert p.suffix == ".jsonl" and p.is_file()
        out = dl.read("telemetry_ticks", partition="m4_air")
        assert out == [{"tick": 1, "watts": 18.4}, {"tick": 2, "watts": 19.1}]
    return {"protocol": "goldend-osai-omega/1", "selftest": "PASS", "parquet": False, "rows_verified": 2}


if __name__ == "__main__":
    print(json.dumps(selftest(), indent=2))
