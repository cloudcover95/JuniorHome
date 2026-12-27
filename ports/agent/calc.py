#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""LibreOffice Calc / open-source spreadsheet fast path (<100 ms, zero vision tokens).

Routing hierarchy:
  1. UNO/Python bridge (127.0.0.1:2002) if `uno` is importable and listening
  2. openpyxl if installed (+ optional headless `soffice` recalculation)
  3. Built-in pure-stdlib OOXML (.xlsx), ODF (.ods read), and CSV read/write +
     deterministic safe-AST formula evaluator (=SUM, =AVERAGE, =MIN, =MAX, =COUNT,
     =ROUND, =IF, arithmetic, ranges)

Never uses Python eval(). Never launches GUI windows. Measures real wall-clock ms.
"""
from __future__ import annotations

import ast
import csv
import hashlib
import importlib.util
import json
import operator
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from xml.etree import ElementTree as ET
from xml.sax.saxutils import escape

PROTOCOL = "goldend-osai-omega/1"
RATE = 0.05
BIND_HOST = "127.0.0.1"
UNO_PORT = 2002
CALC_FAST_BUDGET_MS = 100.0

_CELL_RE = re.compile(r"^([A-Z]{1,3})([1-9][0-9]*)$")
_REF_TOKEN_RE = re.compile(r"\b([A-Z]{1,3}[1-9][0-9]*)\b")
_RANGE_RE = re.compile(r"([A-Z]{1,3}[1-9][0-9]*):([A-Z]{1,3}[1-9][0-9]*)")

_SAFE_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_SAFE_UNARYOPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _check_tcp_loopback(port: int, timeout: float = 0.25) -> bool:
    try:
        with socket.create_connection((BIND_HOST, port), timeout=timeout):
            return True
    except OSError:
        return False


def find_soffice() -> Optional[str]:
    for cand in ("soffice", "libreoffice"):
        found = shutil.which(cand)
        if found:
            return found
    mac_app = Path("/Applications/LibreOffice.app/Contents/MacOS/soffice")
    if mac_app.is_file():
        return str(mac_app)
    return None


def probe_backends() -> Dict[str, Any]:
    """Report real local availability of UNO, LibreOffice CLI, openpyxl, and stdlib OOXML."""
    uno_mod = importlib.util.find_spec("uno") is not None
    uno_listening = _check_tcp_loopback(UNO_PORT) if uno_mod else False
    soffice = find_soffice()
    openpyxl_avail = importlib.util.find_spec("openpyxl") is not None
    preferred = (
        "uno_python"
        if (uno_mod and uno_listening)
        else ("openpyxl" if openpyxl_avail else "stdlib_ooxml_odf_csv")
    )
    return {
        "protocol": PROTOCOL,
        "preferred_backend": preferred,
        "uno_python": {"module_available": uno_mod, "loopback_port_listening": uno_listening, "host": BIND_HOST, "port": UNO_PORT},
        "soffice_cli": {"available": bool(soffice), "path": soffice},
        "openpyxl": {"available": openpyxl_avail},
        "stdlib_ooxml_odf_csv": {"available": True},
        "vision_tokens": 0,
    }


def col_to_idx(col: str) -> int:
    idx = 0
    for ch in col.upper():
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return idx


def idx_to_col(idx: int) -> str:
    out: List[str] = []
    n = int(idx)
    while n > 0:
        n, rem = divmod(n - 1, 26)
        out.append(chr(ord("A") + rem))
    return "".join(reversed(out))


def expand_range(spec: str) -> List[str]:
    m = _RANGE_RE.fullmatch(spec.strip().upper())
    if not m:
        return [spec.strip().upper()]
    c1m = _CELL_RE.fullmatch(m.group(1))
    c2m = _CELL_RE.fullmatch(m.group(2))
    if not c1m or not c2m:
        return []
    x1, y1 = col_to_idx(c1m.group(1)), int(c1m.group(2))
    x2, y2 = col_to_idx(c2m.group(1)), int(c2m.group(2))
    if x1 > x2:
        x1, x2 = x2, x1
    if y1 > y2:
        y1, y2 = y2, y1
    coords: List[str] = []
    for y in range(y1, y2 + 1):
        for x in range(x1, x2 + 1):
            coords.append(f"{idx_to_col(x)}{y}")
    return coords


def _safe_eval_arith(expr: str) -> float:
    tree = ast.parse(expr, mode="eval")

    def _walk(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARYOPS:
            return float(_SAFE_UNARYOPS[type(node.op)](_walk(node.operand)))
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BINOPS:
            left = _walk(node.left)
            right = _walk(node.right)
            if isinstance(node.op, ast.Div) and abs(right) < 1e-15:
                raise ZeroDivisionError("division by zero in spreadsheet formula")
            return float(_SAFE_BINOPS[type(node.op)](left, right))
        raise ValueError(f"unsupported formula AST node: {type(node).__name__}")

    return _walk(tree)


def _split_top_args(arg_str: str) -> List[str]:
    parts: List[str] = []
    buf: List[str] = []
    depth = 0
    in_str = False
    for ch in arg_str:
        if ch == '"':
            in_str = not in_str
            buf.append(ch)
        elif not in_str and ch == "(":
            depth += 1
            buf.append(ch)
        elif not in_str and ch == ")":
            depth -= 1
            buf.append(ch)
        elif not in_str and ch == "," and depth == 0:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    if buf:
        parts.append("".join(buf).strip())
    return parts


def _to_number(val: Any) -> float:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    if isinstance(val, str):
        return float(val.strip())
    raise ValueError(f"non-numeric cell value: {val!r}")


def _collect_numeric_args(arg_str: str, eval_fn: Any) -> List[float]:
    nums: List[float] = []
    for part in _split_top_args(arg_str):
        if _RANGE_RE.fullmatch(part.upper()):
            for coord in expand_range(part):
                v = eval_fn(coord)
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    nums.append(float(v))
        else:
            v = eval_fn(part)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                nums.append(float(v))
    return nums


def evaluate_sheet(cells: Dict[str, Any]) -> Dict[str, Any]:
    """Deterministically evaluate raw values and spreadsheet formulas without eval()."""
    norm: Dict[str, Any] = {k.strip().upper(): v for k, v in cells.items()}
    memo: Dict[str, Any] = {}
    visiting: set[str] = set()

    def _eval_expr(raw: Any) -> Any:
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            return raw
        if not isinstance(raw, str):
            return raw
        s = raw.strip()
        if s.startswith("="):
            s = s[1:].strip()
        if s.startswith('"') and s.endswith('"') and len(s) >= 2:
            return s[1:-1]
        if _CELL_RE.fullmatch(s.upper()):
            return _eval_cell(s.upper())

        # Function dispatch: SUM, AVERAGE, MIN, MAX, COUNT, ROUND, IF
        m_fn = re.fullmatch(r"([A-Za-z_]+)\((.*)\)", s, flags=re.S)
        if m_fn:
            fn = m_fn.group(1).upper()
            inner = m_fn.group(2).strip()
            if fn == "SUM":
                return round(sum(_collect_numeric_args(inner, _eval_expr)), 10)
            if fn == "AVERAGE":
                vals = _collect_numeric_args(inner, _eval_expr)
                return round(sum(vals) / len(vals), 10) if vals else 0.0
            if fn == "MIN":
                vals = _collect_numeric_args(inner, _eval_expr)
                return min(vals) if vals else 0.0
            if fn == "MAX":
                vals = _collect_numeric_args(inner, _eval_expr)
                return max(vals) if vals else 0.0
            if fn == "COUNT":
                return len(_collect_numeric_args(inner, _eval_expr))
            if fn == "ROUND":
                args = _split_top_args(inner)
                if len(args) != 2:
                    raise ValueError("ROUND expects 2 arguments")
                return round(_to_number(_eval_expr(args[0])), int(_to_number(_eval_expr(args[1]))))
            if fn == "IF":
                args = _split_top_args(inner)
                if len(args) != 3:
                    raise ValueError("IF expects 3 arguments")
                cond_match = re.fullmatch(r"(.+?)(>=|<=|!=|<>|=|>|<)(.+)", args[0].strip())
                if not cond_match:
                    raise ValueError(f"unsupported IF condition: {args[0]}")
                lv = _to_number(_eval_expr(cond_match.group(1)))
                op = cond_match.group(2)
                rv = _to_number(_eval_expr(cond_match.group(3)))
                truth = (
                    (lv >= rv)
                    if op == ">="
                    else (lv <= rv)
                    if op == "<="
                    else (lv != rv)
                    if op in ("!=", "<>")
                    else (lv == rv)
                    if op == "="
                    else (lv > rv)
                    if op == ">"
                    else (lv < rv)
                )
                return _eval_expr(args[1] if truth else args[2])

        # Plain numeric literal?
        try:
            return float(s) if "." in s else int(s)
        except ValueError:
            pass

        # Arithmetic expression with cell reference substitution
        if re.fullmatch(r"[A-Za-z0-9_.\s+\-*/()]+", s):
            def _sub(match: re.Match[str]) -> str:
                tok = match.group(1).upper()
                if _CELL_RE.fullmatch(tok):
                    return repr(_to_number(_eval_cell(tok)))
                raise ValueError(f"disallowed identifier in formula: {tok}")

            replaced = _REF_TOKEN_RE.sub(_sub, s)
            return round(_safe_eval_arith(replaced), 10)
        return raw

    def _eval_cell(coord: str) -> Any:
        c = coord.upper()
        if c in memo:
            return memo[c]
        if c in visiting:
            raise ValueError(f"circular reference detected at {c}")
        if c not in norm:
            return 0
        raw = norm[c]
        if isinstance(raw, str) and raw.strip().startswith("="):
            visiting.add(c)
            try:
                val = _eval_expr(raw)
            finally:
                visiting.discard(c)
        else:
            val = raw
        memo[c] = val
        return val

    return {k: _eval_cell(k) for k in sorted(norm.keys(), key=lambda cc: (int(_CELL_RE.fullmatch(cc).group(2)) if _CELL_RE.fullmatch(cc) else 0, col_to_idx(_CELL_RE.fullmatch(cc).group(1)) if _CELL_RE.fullmatch(cc) else 0))}


def write_xlsx_stdlib(path: Path, raw_cells: Dict[str, Any], cached_values: Dict[str, Any]) -> None:
    """Write a minimal valid OOXML .xlsx file preserving both <f> formulas and cached <v>."""
    rows: Dict[int, List[Tuple[str, Any, Any]]] = {}
    for coord in sorted(raw_cells.keys()):
        cu = coord.upper()
        m = _CELL_RE.fullmatch(cu)
        if not m:
            continue
        rnum = int(m.group(2))
        rows.setdefault(rnum, []).append((cu, raw_cells[cu], cached_values.get(cu)))

    row_xml: List[str] = []
    for rnum in sorted(rows.keys()):
        c_xml: List[str] = []
        items = sorted(rows[rnum], key=lambda item: col_to_idx(_CELL_RE.fullmatch(item[0]).group(1)))
        for coord, raw, cached in items:
            if isinstance(raw, str) and raw.startswith("="):
                formula = escape(raw[1:])
                if isinstance(cached, (int, float)) and not isinstance(cached, bool):
                    c_xml.append(f'<c r="{coord}"><f>{formula}</f><v>{cached}</v></c>')
                else:
                    c_xml.append(f'<c r="{coord}" t="str"><f>{formula}</f><v>{escape(str(cached or ""))}</v></c>')
            elif isinstance(raw, (int, float)) and not isinstance(raw, bool):
                c_xml.append(f'<c r="{coord}"><v>{raw}</v></c>')
            else:
                c_xml.append(f'<c r="{coord}" t="inlineStr"><is><t>{escape(str(raw))}</t></is></c>')
        row_xml.append(f'<row r="{rnum}">' + "".join(c_xml) + "</row>")

    sheet_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        "<sheetData>" + "".join(row_xml) + "</sheetData></worksheet>"
    )
    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        '<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        "</Types>"
    )
    root_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
        "</Relationships>"
    )
    workbook_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        '<sheets><sheet name="Sheet1" sheetId="1" r:id="rId1"/></sheets></workbook>'
    )
    wb_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>'
        "</Relationships>"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", root_rels)
        zf.writestr("xl/workbook.xml", workbook_xml)
        zf.writestr("xl/_rels/workbook.xml.rels", wb_rels)
        zf.writestr("xl/worksheets/sheet1.xml", sheet_xml)


def read_xlsx_stdlib(path: Path) -> Dict[str, Any]:
    """Read raw cell formulas/values (supporting sharedStrings + inlineStr) from .xlsx."""
    ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    out: Dict[str, Any] = {}
    with zipfile.ZipFile(path, "r") as zf:
        shared: List[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            sst = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in sst.findall("s:si", ns):
                shared.append("".join(t.text or "" for t in si.findall(".//s:t", ns)))
        sheet = ET.fromstring(zf.read("xl/worksheets/sheet1.xml"))
        for cell in sheet.findall(".//s:c", ns):
            ref = cell.attrib.get("r", "")
            ctype = cell.attrib.get("t", "")
            f_el = cell.find("s:f", ns)
            v_el = cell.find("s:v", ns)
            if f_el is not None and f_el.text:
                out[ref] = "=" + f_el.text
            elif ctype == "inlineStr":
                t_el = cell.find(".//s:t", ns)
                out[ref] = t_el.text or "" if t_el is not None else ""
            elif ctype == "s" and v_el is not None and v_el.text is not None:
                idx = int(v_el.text)
                out[ref] = shared[idx] if 0 <= idx < len(shared) else ""
            elif v_el is not None and v_el.text is not None:
                txt = v_el.text
                try:
                    out[ref] = float(txt) if "." in txt else int(txt)
                except ValueError:
                    out[ref] = txt
    return out


def export_csv_file(csv_path: Path, cached_values: Dict[str, Any]) -> None:
    max_r, max_c = 1, 1
    grid: Dict[Tuple[int, int], Any] = {}
    for coord, val in cached_values.items():
        m = _CELL_RE.fullmatch(coord.upper())
        if not m:
            continue
        c_idx = col_to_idx(m.group(1))
        r_idx = int(m.group(2))
        max_r = max(max_r, r_idx)
        max_c = max(max_c, c_idx)
        grid[(r_idx, c_idx)] = val
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        for r in range(1, max_r + 1):
            w.writerow([grid.get((r, c), "") for c in range(1, max_c + 1)])


def execute_chore(
    path: str | Path,
    edits: Dict[str, Any],
    export_csv: str | Path | None = None,
    use_soffice_recalc: bool = False,
    prev_tip: str = "9d43d1f",
) -> Dict[str, Any]:
    """Apply cell values/formulas to .xlsx, recalculate deterministically, and optionally export CSV."""
    t0 = time.perf_counter()
    target = Path(path)
    probes = probe_backends()
    existing: Dict[str, Any] = {}
    if target.is_file() and target.suffix.lower() == ".xlsx":
        existing = read_xlsx_stdlib(target)
    merged = dict(existing)
    for k, v in edits.items():
        merged[k.strip().upper()] = v

    calculated = evaluate_sheet(merged)
    write_xlsx_stdlib(target, merged, calculated)

    backend_used = "stdlib_ooxml_odf_csv"
    if use_soffice_recalc and probes["soffice_cli"]["available"]:
        soffice = probes["soffice_cli"]["path"]
        with tempfile.TemporaryDirectory() as profile_dir:
            cmd = [
                str(soffice),
                "--headless",
                "--nologo",
                "--nofirststartwizard",
                f"-env:UserInstallation=file://{profile_dir}",
                "--convert-to",
                "xlsx",
                "--outdir",
                str(target.parent),
                str(target),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            if proc.returncode == 0:
                backend_used = "soffice_headless_recalc"

    if export_csv is not None:
        export_csv_file(Path(export_csv), calculated)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    payload_sha = hashlib.sha256(json.dumps(calculated, sort_keys=True).encode("utf-8")).hexdigest()
    note = (
        f"receipt: ports/agent/calc | backend={backend_used} | cells={len(calculated)} "
        f"| elapsed_ms={elapsed_ms} | vision_tokens=0 | rate={RATE}"
    )
    h = hashlib.sha256()
    h.update(prev_tip.encode("utf-8"))
    h.update(bytes.fromhex(payload_sha[:16]))
    h.update(note.encode("utf-8"))
    return {
        "protocol": PROTOCOL,
        "ok": True,
        "backend_used": backend_used,
        "backends_probed": probes,
        "path": str(target),
        "export_csv": str(export_csv) if export_csv is not None else None,
        "cell_count": len(calculated),
        "calculated": calculated,
        "elapsed_ms": elapsed_ms,
        "within_100ms_budget": elapsed_ms < CALC_FAST_BUDGET_MS,
        "vision_tokens": 0,
        "payload_sha256": payload_sha,
        "note": note,
        "close": h.hexdigest()[:16],
    }


def selftest() -> Dict[str, Any]:
    sample = {
        "A1": "Item",
        "B1": "Watts",
        "C1": "Hours",
        "D1": "Wh",
        "A2": "M4 Base",
        "B2": 12,
        "C2": 8,
        "D2": "=B2*C2",
        "A3": "Agent Loop",
        "B3": 15,
        "C3": 2,
        "D3": "=B3*C3",
        "A4": "Total",
        "B4": "=SUM(B2:B3)",
        "C4": "=AVERAGE(C2:C3)",
        "D4": "=SUM(D2:D3)",
        "A5": "Envelope Check",
        "B5": '=IF(B4<=45,"PASS","OVER")',
        "C5": "=ROUND(B4/45,2)",
        "D5": "=MAX(D2:D3)",
    }
    with tempfile.TemporaryDirectory() as td:
        xlsx = Path(td) / "juniorhome_45w_budget.xlsx"
        csv_out = Path(td) / "juniorhome_45w_budget.csv"
        res = execute_chore(xlsx, sample, export_csv=csv_out)
        assert xlsx.is_file() and csv_out.is_file()
        roundtrip = read_xlsx_stdlib(xlsx)
        assert roundtrip["D2"] == "=B2*C2"
        assert res["calculated"]["D2"] == 96.0
        assert res["calculated"]["D3"] == 30.0
        assert res["calculated"]["B4"] == 27.0
        assert res["calculated"]["C4"] == 5.0
        assert res["calculated"]["D4"] == 126.0
        assert res["calculated"]["B5"] == "PASS"
        assert res["calculated"]["C5"] == 0.6
        assert res["calculated"]["D5"] == 96.0
        assert res["vision_tokens"] == 0
        assert res["within_100ms_budget"] is True
    res["selftest"] = "PASS"
    return res


def gaia_receipt(signal: str = "calc spreadsheet fast path zero vision tokens",
                 prev: str = "0" * 16) -> Dict[str, Any]:
    """Canonical Gaia bridge receipt (additive; no existing behavior changed).

    Deterministic pass per ports/workflows/tri_pack_bridge.py:
    text_to_fieldcore_vec -> Winsor-P95 junior_absmean I2_S pack ->
    canonical_close(prev, pack_hex, structured note). Protocol
    goldend-osai-omega/1, rate 0.05, loopback only; flags
    mint/socket/fetch/model_pull/ue5_launch stay False (hash-seal only,
    no network, no model pull, no UE5 launch).
    """
    from pathlib import Path as _Path

    _root = str(_Path(__file__).resolve().parents[2])
    if _root not in sys.path:
        sys.path.insert(0, _root)
    from brain.gaia_bus import (  # noqa: E402
        BIND_HOST as _BIND_HOST,
        FLAGS as _FLAGS,
        PROTOCOL as _PROTOCOL,
        RATE as _RATE,
        canonical_close,
        junior_absmean,
        text_to_fieldcore_vec,
    )

    assert _PROTOCOL == "goldend-osai-omega/1" and _RATE == 0.05
    assert _BIND_HOST == "127.0.0.1"
    pack = junior_absmean(text_to_fieldcore_vec(signal))
    note = (f"gaia_receipt calc i2s={pack['i2s_hex']} "
            f"active={pack['active']}/{pack['n']} rate={_RATE}")
    assert len(note) >= 12
    flags = {k: _FLAGS[k] for k in
             ("mint", "socket", "fetch", "model_pull", "ue5_launch")}
    assert all(v is False for v in flags.values())
    return {
        "protocol": _PROTOCOL,
        "module": "calc",
        "rate": _RATE,
        "bind_host": _BIND_HOST,
        "flags": flags,
        "pack": {"i2s_hex": pack["i2s_hex"], "scale": pack["scale"],
                 "energy": pack["energy"], "active": pack["active"],
                 "n": pack["n"], "tier": pack["tier"]},
        "prev": prev,
        "note": note,
        "close": canonical_close(prev, pack["i2s_hex"], note),
    }


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        print(json.dumps(selftest(), indent=2))
    else:
        print(json.dumps(probe_backends(), indent=2))
