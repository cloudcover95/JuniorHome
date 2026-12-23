"""JuniorClimbs gym records with SQLite storage (~/.local/share/juniorhome/climbs.sqlite3).

Protocol: goldend-osai-omega/1
Reuses the repo's own rules from src/juniorclimbs (MemberManager, WaiverManager, POS, Ledger)
when importable, and falls back to an equivalent local rule engine if src/juniorclimbs cannot
be imported on an unpatched tree. Members start PENDING, a signed waiver makes them ACTIVE,
only ACTIVE members can check in, sales are recorded in the ledger. Every SQLite connection
is explicitly committed/rolled back and closed. No payment processing.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date, datetime
from enum import Enum
import json
import sqlite3
import sys
import uuid
from pathlib import Path

from . import gate, paths

SCHEMA = """
CREATE TABLE IF NOT EXISTS members (
  id TEXT PRIMARY KEY, full_name TEXT NOT NULL, email TEXT, phone TEXT, date_of_birth TEXT,
  status TEXT NOT NULL, current_balance REAL NOT NULL DEFAULT 0, membership_tier TEXT,
  membership_expires TEXT, notes TEXT DEFAULT '', created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS waivers (
  id TEXT PRIMARY KEY, member_id TEXT NOT NULL REFERENCES members(id), signed_at TEXT NOT NULL,
  version TEXT NOT NULL, signature_name TEXT, answers TEXT);
CREATE TABLE IF NOT EXISTS checkins (
  id TEXT PRIMARY KEY, member_id TEXT NOT NULL REFERENCES members(id), timestamp TEXT NOT NULL, method TEXT);
CREATE TABLE IF NOT EXISTS transactions (
  id TEXT PRIMARY KEY, member_id TEXT NOT NULL REFERENCES members(id), type TEXT NOT NULL, amount REAL NOT NULL,
  payment_method TEXT NOT NULL, timestamp TEXT NOT NULL, description TEXT, tax_amount REAL DEFAULT 0,
  balance_after REAL DEFAULT 0);
CREATE TABLE IF NOT EXISTS history (
  seq INTEGER PRIMARY KEY AUTOINCREMENT, member_id TEXT NOT NULL, timestamp TEXT NOT NULL, event TEXT NOT NULL,
  data TEXT);
"""


# ---------- local fallback rules (used only if src/juniorclimbs fails to import) ----------
class _LocalMembershipStatus(Enum):
    PENDING = "pending"
    ACTIVE = "active"
    SUSPENDED = "suspended"
    EXPIRED = "expired"


class _LocalTransactionType(Enum):
    DAY_PASS = "day_pass"
    MEMBERSHIP = "membership"
    MERCH = "merch"
    FOOD_DRINK = "food_drink"
    OTHER = "other"


class _LocalPaymentMethod(Enum):
    CASH = "cash"
    CARD = "card"
    ACCOUNT_BALANCE = "account_balance"
    OTHER = "other"


@dataclass
class _LocalMember:
    full_name: str
    email: str | None = None
    phone: str | None = None
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    date_of_birth: date | None = None
    status: _LocalMembershipStatus = _LocalMembershipStatus.PENDING
    current_balance: float = 0.0
    membership_tier: str | None = None
    membership_expires: datetime | None = None
    created_at: datetime = field(default_factory=datetime.now)


@dataclass
class _LocalWaiver:
    member_id: str
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    signed_at: datetime = field(default_factory=datetime.now)
    version: str = "1.0"


@dataclass
class _LocalCheckIn:
    member_id: str
    method: str = "manual"
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class _LocalTransaction:
    member_id: str
    type: _LocalTransactionType
    amount: float
    payment_method: _LocalPaymentMethod
    description: str = ""
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: datetime = field(default_factory=datetime.now)
    tax_amount: float = 0.0
    balance_after: float = 0.0


class _LocalMemberManager:
    def __init__(self):
        self.members: dict[str, _LocalMember] = {}
        self.waivers: dict[str, _LocalWaiver] = {}
        self.history: dict[str, list[dict]] = {}

    def _log(self, mid: str, event: str, data: dict) -> None:
        self.history.setdefault(mid, []).append(
            {"timestamp": datetime.now().isoformat(), "event": event, "data": data}
        )

    def create_member(self, full_name: str, email: str | None = None, phone: str | None = None) -> _LocalMember:
        mem = _LocalMember(full_name=full_name, email=email, phone=phone)
        self.members[mem.id] = mem
        self._log(mem.id, "member_created", {"full_name": full_name})
        return mem

    def sign_waiver(self, member_id: str, signature_data: str = "") -> _LocalWaiver | None:
        mem = self.members.get(member_id)
        if not mem:
            return None
        w = _LocalWaiver(member_id=member_id)
        self.waivers[w.id] = w
        mem.status = _LocalMembershipStatus.ACTIVE
        self._log(member_id, "waiver_signed", {"waiver_id": w.id, "signature": signature_data})
        return w

    def check_in(self, member_id: str, method: str = "manual") -> _LocalCheckIn | None:
        mem = self.members.get(member_id)
        if not mem or mem.status != _LocalMembershipStatus.ACTIVE:
            return None
        ci = _LocalCheckIn(member_id=member_id, method=method)
        self._log(member_id, "check_in", {"checkin_id": ci.id, "method": method})
        return ci


class _LocalLedger:
    def __init__(self):
        self.transactions: list[_LocalTransaction] = []


class _LocalPOS:
    def __init__(self, mm: _LocalMemberManager, ledger: _LocalLedger):
        self.mm = mm
        self.ledger = ledger

    def sell_to_member(self, member_id: str, item_type: _LocalTransactionType, amount: float,
                       payment_method: _LocalPaymentMethod, description: str = "") -> bool:
        mem = self.mm.members.get(member_id)
        if not mem or amount <= 0:
            return False
        if payment_method == _LocalPaymentMethod.ACCOUNT_BALANCE:
            if mem.current_balance < amount:
                return False
            mem.current_balance -= amount
        tx = _LocalTransaction(
            member_id=member_id, type=item_type, amount=amount,
            payment_method=payment_method, description=description,
            balance_after=mem.current_balance,
        )
        self.ledger.transactions.append(tx)
        self.mm._log(member_id, "sale", {"transaction_id": tx.id, "amount": amount, "type": item_type.value})
        return True


class _LocalWaiverManager:
    def __init__(self, mm: _LocalMemberManager):
        self.mm = mm

    def create_waiver_session(self, member_id: str) -> dict:
        return {"member_id": member_id}

    def submit_waiver(self, session: dict, answers: list[bool], signature: str) -> dict:
        if not all(answers) or not signature.strip():
            return {"ok": False}
        w = self.mm.sign_waiver(session["member_id"], signature_data=signature.strip())
        return {"ok": bool(w), "waiver_id": w.id if w else None}


class _LocalModelsMod:
    MembershipStatus = _LocalMembershipStatus
    TransactionType = _LocalTransactionType
    PaymentMethod = _LocalPaymentMethod
    Member = _LocalMember
    Waiver = _LocalWaiver


class _LocalMMMod:
    MemberManager = _LocalMemberManager


class _LocalLedgerMod:
    Ledger = _LocalLedger


class _LocalPOSMod:
    POS = _LocalPOS


class _LocalWaiverMod:
    DEFAULT_WAIVER_QUESTIONS = [
        "I understand indoor climbing involves inherent risks of injury.",
        "I agree to follow all gym safety rules and staff instructions.",
        "I confirm the information I provided is accurate.",
    ]
    WaiverManager = _LocalWaiverManager


def db_path() -> Path:
    return paths.data_dir() / "climbs.sqlite3"


def _repo():
    root = str(paths.juniorhome_root())
    if root not in sys.path:
        sys.path.insert(0, root)
    try:
        from src.juniorclimbs import ledger, member_manager, models, pos, waiver
        return models, member_manager, ledger, pos, waiver, "src.juniorclimbs"
    except Exception:
        return _LocalModelsMod, _LocalMMMod, _LocalLedgerMod, _LocalPOSMod, _LocalWaiverMod, "local_fallback"


class Result(dict):
    @property
    def ok(self) -> bool:
        return bool(self.get("ok"))


def ok(**kw) -> Result:
    return Result(ok=True, **kw)


def fail(msg: str, **kw) -> Result:
    return Result(ok=False, error=msg, **kw)


class Climbs:
    def __init__(self, path: Path | None = None):
        self.path = Path(path) if path else db_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        (self.models, self.mm_mod, self.ledger_mod, self.pos_mod,
         self.waiver_mod, self.rules_source) = _repo()
        with self._conn() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def _conn(self):
        c = sqlite3.connect(str(self.path))
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA foreign_keys=ON")
        try:
            yield c
            c.commit()
        except Exception:
            c.rollback()
            raise
        finally:
            c.close()

    # ---------- loading repo objects from SQLite ----------
    def _load_mm(self):
        m = self.models
        mm = self.mm_mod.MemberManager()
        with self._conn() as c:
            for r in c.execute("SELECT * FROM members"):
                mem = m.Member(full_name=r["full_name"], email=r["email"], phone=r["phone"])
                mem.id = r["id"]
                mem.status = m.MembershipStatus(r["status"])
                mem.current_balance = r["current_balance"]
                mem.membership_tier = r["membership_tier"]
                mem.created_at = datetime.fromisoformat(r["created_at"])
                if r["date_of_birth"]:
                    mem.date_of_birth = date.fromisoformat(r["date_of_birth"])
                if r["membership_expires"]:
                    mem.membership_expires = datetime.fromisoformat(r["membership_expires"])
                mm.members[mem.id] = mem
            for r in c.execute("SELECT * FROM waivers"):
                w = m.Waiver(member_id=r["member_id"])
                w.id = r["id"]
                w.signed_at = datetime.fromisoformat(r["signed_at"])
                w.version = r["version"]
                mm.waivers[w.id] = w
            for r in c.execute("SELECT * FROM history ORDER BY seq"):
                mm.history.setdefault(r["member_id"], []).append(
                    {"timestamp": r["timestamp"], "event": r["event"], "data": json.loads(r["data"] or "{}")})
        return mm

    def _save_mm(self, c, mm, before_hist: dict) -> None:
        for mem in mm.members.values():
            c.execute("""INSERT INTO members (id, full_name, email, phone, date_of_birth, status, current_balance,
                         membership_tier, membership_expires, created_at) VALUES (?,?,?,?,?,?,?,?,?,?)
                         ON CONFLICT(id) DO UPDATE SET full_name=excluded.full_name, email=excluded.email,
                         phone=excluded.phone, status=excluded.status, current_balance=excluded.current_balance,
                         membership_tier=excluded.membership_tier, membership_expires=excluded.membership_expires""",
                      (mem.id, mem.full_name, mem.email, mem.phone,
                       mem.date_of_birth.isoformat() if mem.date_of_birth else None, mem.status.value,
                       mem.current_balance, mem.membership_tier,
                       mem.membership_expires.isoformat() if mem.membership_expires else None,
                       mem.created_at.isoformat()))
        for w in mm.waivers.values():
            c.execute("INSERT OR IGNORE INTO waivers (id, member_id, signed_at, version) VALUES (?,?,?,?)",
                      (w.id, w.member_id, w.signed_at.isoformat(), w.version))
        for mid, events in mm.history.items():
            start = before_hist.get(mid, 0)
            for ev in events[start:]:
                c.execute("INSERT INTO history (member_id, timestamp, event, data) VALUES (?,?,?,?)",
                          (mid, ev["timestamp"], ev["event"], json.dumps(ev["data"], default=str)))

    @staticmethod
    def _hist_counts(mm) -> dict:
        return {k: len(v) for k, v in mm.history.items()}

    # ---------- queries ----------
    def members(self, search: str = "") -> list[dict]:
        q = "SELECT * FROM members"
        args: tuple = ()
        if search:
            like = f"%{search}%"
            q += " WHERE full_name LIKE ? OR email LIKE ? OR phone LIKE ? OR id LIKE ?"
            args = (like, like, like, like)
        with self._conn() as c:
            rows = [dict(r) for r in c.execute(q + " ORDER BY full_name COLLATE NOCASE", args)]
            signed = {r[0] for r in c.execute("SELECT DISTINCT member_id FROM waivers")}
        for r in rows:
            r["waiver_signed"] = r["id"] in signed
        return rows

    def member(self, member_id: str) -> dict | None:
        with self._conn() as c:
            r = c.execute("SELECT * FROM members WHERE id=?", (member_id,)).fetchone()
            if not r:
                return None
            d = dict(r)
            d["waiver_signed"] = bool(c.execute("SELECT 1 FROM waivers WHERE member_id=?", (member_id,)).fetchone())
            return d

    def checkins(self, limit: int = 100) -> list[dict]:
        with self._conn() as c:
            return [dict(r) for r in c.execute(
                "SELECT k.*, m.full_name FROM checkins k JOIN members m ON m.id=k.member_id "
                "ORDER BY k.timestamp DESC LIMIT ?", (limit,))]

    def sales(self, limit: int = 200) -> list[dict]:
        with self._conn() as c:
            return [dict(r) for r in c.execute(
                "SELECT t.*, m.full_name FROM transactions t JOIN members m ON m.id=t.member_id "
                "ORDER BY t.timestamp DESC LIMIT ?", (limit,))]

    def waivers(self) -> list[dict]:
        with self._conn() as c:
            return [dict(r) for r in c.execute(
                "SELECT w.*, m.full_name FROM waivers w JOIN members m ON m.id=w.member_id ORDER BY w.signed_at DESC")]

    def waiver_questions(self) -> list[str]:
        return list(self.waiver_mod.DEFAULT_WAIVER_QUESTIONS)

    def counts(self) -> dict:
        with self._conn() as c:
            return {t: c.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                    for t in ("members", "waivers", "checkins", "transactions")}

    # ---------- actions ----------
    def add_member(self, full_name: str, email: str = "", phone: str = "", dob: str = "") -> Result:
        full_name = (full_name or "").strip()
        if not full_name:
            return fail("Full name is required; nothing was saved.")
        if len(full_name) > 120:
            return fail("Full name is too long (max 120 characters); nothing was saved.")
        email = (email or "").strip()
        if email and ("@" not in email or " " in email):
            return fail("Email address is not valid; nothing was saved.")
        dob_val = None
        if dob:
            try:
                dob_val = date.fromisoformat(dob.strip())
            except ValueError:
                return fail("Date of birth must be YYYY-MM-DD; nothing was saved.")
        mm = self._load_mm()
        before = self._hist_counts(mm)
        mem = mm.create_member(full_name, email or None, (phone or "").strip() or None)
        if dob_val:
            mem.date_of_birth = dob_val
        try:
            with self._conn() as c:
                self._save_mm(c, mm, before)
        except sqlite3.Error as e:
            return fail(f"Database error, member not saved: {e}")
        if not self.member(mem.id):
            return fail("Member was not stored.")
        gate.record("climbs.add_member", {"member_id": mem.id})
        return ok(member_id=mem.id, status=mem.status.value,
                  message=f"Member {full_name} saved as pending. Sign the waiver to activate.")

    def find_member(self, key: str) -> dict | None:
        key = (key or "").strip()
        if not key:
            return None
        m = self.member(key)
        if m:
            return m
        with self._conn() as c:
            rows = c.execute("SELECT id FROM members WHERE lower(full_name)=lower(?) OR lower(email)=lower(?)",
                             (key, key)).fetchall()
        if len(rows) == 1:
            return self.member(rows[0][0])
        return None

    def sign_waiver(self, member_key: str, answers: list[bool], signature_name: str) -> Result:
        mem = self.find_member(member_key)
        if not mem:
            return fail("Member not found. Add the member first; no waiver was saved.")
        qs = self.waiver_questions()
        if len(answers) != len(qs) or not all(answers):
            return fail("Every waiver question must be answered Yes; no waiver was saved.")
        if not (signature_name or "").strip():
            return fail("Type the signer's full name as the signature; no waiver was saved.")
        mm = self._load_mm()
        wm = self.waiver_mod.WaiverManager(mm)
        before = self._hist_counts(mm)
        wid = None
        if hasattr(wm, "create_waiver_session") and hasattr(wm, "submit_waiver"):
            session = wm.create_waiver_session(mem["id"])
            res = wm.submit_waiver(session, [bool(a) for a in answers], signature_name.strip())
            if isinstance(res, dict) and res.get("waiver_id"):
                wid = res["waiver_id"]
        if not wid:
            w = mm.sign_waiver(mem["id"], signature_data=signature_name.strip())
            if not w:
                return fail("Waiver could not be recorded; nothing was saved.")
            wid = w.id
        elif wid not in mm.waivers:
            w = mm.sign_waiver(mem["id"], signature_data=signature_name.strip())
            wid = w.id if w else wid
        try:
            with self._conn() as c:
                self._save_mm(c, mm, before)
                c.execute("UPDATE waivers SET signature_name=?, answers=? WHERE id=?",
                          (signature_name.strip(), json.dumps([bool(a) for a in answers]), wid))
                stored = c.execute("SELECT 1 FROM waivers WHERE id=?", (wid,)).fetchone()
        except sqlite3.Error as e:
            return fail(f"Database error, waiver not saved: {e}")
        if not stored:
            return fail("Waiver was not stored.")
        gate.record("climbs.sign_waiver", {"member_id": mem["id"], "waiver_id": wid})
        after = self.member(mem["id"])
        return ok(waiver_id=wid, status=after["status"],
                  message=f"Waiver saved for {mem['full_name']}. Status: {after['status']}.")

    def check_in(self, member_key: str, method: str = "manual") -> Result:
        mem = self.find_member(member_key)
        if not mem:
            return fail("Member not found; no check-in was recorded.")
        mm = self._load_mm()
        before = self._hist_counts(mm)
        ci = mm.check_in(mem["id"], method=method)
        if ci is None:
            return fail(f"{mem['full_name']} is {mem['status']}, not active"
                        + (" (waiver not signed)" if not mem["waiver_signed"] else "") + "; no check-in was recorded.")
        try:
            with self._conn() as c:
                c.execute("INSERT INTO checkins (id, member_id, timestamp, method) VALUES (?,?,?,?)",
                          (ci.id, ci.member_id, ci.timestamp.isoformat(), ci.method))
                self._save_mm(c, mm, before)
                stored = c.execute("SELECT 1 FROM checkins WHERE id=?", (ci.id,)).fetchone()
        except sqlite3.Error as e:
            return fail(f"Database error, check-in not saved: {e}")
        if not stored:
            return fail("Check-in was not stored.")
        gate.record("climbs.check_in", {"member_id": mem["id"], "checkin_id": ci.id})
        return ok(checkin_id=ci.id, message=f"Checked in {mem['full_name']}.")

    def sell(self, member_key: str, item_type: str, amount, payment_method: str = "cash", description: str = "") -> Result:
        m = self.models
        mem = self.find_member(member_key)
        if not mem:
            return fail("Member not found; no sale was recorded.")
        try:
            amount = float(amount)
        except (TypeError, ValueError):
            return fail("Amount must be a number; no sale was recorded.")
        if not amount > 0 or amount > 100000:
            return fail("Amount must be greater than 0; no sale was recorded.")
        try:
            tt = m.TransactionType(item_type)
            pm = m.PaymentMethod(payment_method)
        except ValueError:
            return fail("Unknown item type or payment method; no sale was recorded.")
        mm = self._load_mm()
        ledger = self.ledger_mod.Ledger()
        pos = self.pos_mod.POS(mm, ledger)
        before = self._hist_counts(mm)
        if pm == m.PaymentMethod.ACCOUNT_BALANCE and mm.members[mem["id"]].current_balance < amount:
            return fail("Account balance is too low; no sale was recorded.")
        res = pos.sell_to_member(mem["id"], tt, amount, pm, description=description)
        if not res:
            return fail("Sale was refused by the POS rules; no sale was recorded.")
        tx = ledger.transactions[-1]
        try:
            with self._conn() as c:
                c.execute("""INSERT INTO transactions (id, member_id, type, amount, payment_method, timestamp,
                             description, tax_amount, balance_after) VALUES (?,?,?,?,?,?,?,?,?)""",
                          (tx.id, tx.member_id, tx.type.value, tx.amount, tx.payment_method.value,
                           tx.timestamp.isoformat(), tx.description, tx.tax_amount, tx.balance_after))
                self._save_mm(c, mm, before)
                stored = c.execute("SELECT 1 FROM transactions WHERE id=?", (tx.id,)).fetchone()
        except sqlite3.Error as e:
            return fail(f"Database error, sale not saved: {e}")
        if not stored:
            return fail("Sale was not stored.")
        gate.record("climbs.sell", {"member_id": mem["id"], "transaction_id": tx.id})
        return ok(transaction_id=tx.id, amount=tx.amount,
                  message=f"Recorded {tt.value.replace('_', ' ')} sale of {tx.amount:.2f} ({pm.value}) for {mem['full_name']}. "
                          "No payment was processed.")

    def set_status(self, member_key: str, status: str) -> Result:
        mem = self.find_member(member_key)
        if not mem:
            return fail("Member not found.")
        if status not in {s.value for s in self.models.MembershipStatus}:
            return fail("Unknown status.")
        with self._conn() as c:
            c.execute("UPDATE members SET status=? WHERE id=?", (status, mem["id"]))
        gate.record("climbs.set_status", {"member_id": mem["id"], "status": status})
        return ok(message=f"{mem['full_name']} is now {status}.")
