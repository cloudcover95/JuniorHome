"""One local supervisor for the native JuniorHome app.

- Starts only the services a screen actually needs (on demand), never at login.
- Health-checks every running service on an interval.
- Restarts a crashed service, limited to N restarts per time window, then marks it failed.
- Handles busy ports: if the preferred port is taken by something else, picks a free
  loopback port and says so.
- Every child binds 127.0.0.1 and runs in its own process group, so stop() ends the whole tree.
- Stops everything cleanly on quit (SIGTERM, then SIGKILL after a grace period).
- Prevents a second instance of the app (exclusive lock in the runtime folder).
No internet access is needed or used.
"""
from __future__ import annotations

import fcntl
import logging
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from . import logs, paths

HOST = "127.0.0.1"
log = logging.getLogger("juniorhome.supervisor")


def port_in_use(port: int, host: str = HOST) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.3)
        return s.connect_ex((host, port)) == 0


def free_port(preferred: int, span: int = 50) -> tuple[int, bool]:
    """Return (port, moved). moved is True when the preferred port was busy."""
    if preferred and not port_in_use(preferred):
        return preferred, False
    for p in range(preferred + 1, preferred + 1 + span):
        if not port_in_use(p):
            return p, True
    with socket.socket() as s:
        s.bind((HOST, 0))
        return s.getsockname()[1], True


def http_ok(url: str, timeout: float = 1.5) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return 200 <= r.status < 400
    except urllib.error.HTTPError as e:
        return 200 <= e.code < 400
    except Exception:
        return False


@dataclass
class ServiceSpec:
    name: str
    label: str
    cmd: Callable[[int], list[str]]          # port -> argv
    cwd: Path | None = None
    preferred_port: int = 0                   # 0 = no port
    health_path: str | None = None            # HTTP health path; None = process alive
    env: dict = field(default_factory=dict)
    startup_timeout: float = 15.0


@dataclass
class ServiceState:
    spec: ServiceSpec
    proc: subprocess.Popen | None = None
    port: int = 0
    port_moved: bool = False
    state: str = "stopped"   # stopped|starting|running|crashed|restarting|failed|missing
    detail: str = ""
    restarts: list = field(default_factory=list)
    started_at: float = 0.0
    wanted: bool = False
    log_handle: object = None

    def to_dict(self) -> dict:
        return {"name": self.spec.name, "label": self.spec.label, "state": self.state, "detail": self.detail,
                "port": self.port or None, "port_moved": self.port_moved,
                "pid": self.proc.pid if self.proc and self.proc.poll() is None else None,
                "restarts": len(self.restarts), "wanted": self.wanted}


class Supervisor:
    def __init__(self, settings: dict | None = None):
        s = settings or {}
        self.restart_limit = int(s.get("restart_limit", 3))
        self.restart_window = float(s.get("restart_window_s", 120))
        self.interval = float(s.get("health_interval_s", 3))
        self.log_max_bytes = int(s.get("log_max_bytes", 1_000_000))
        self.log_backups = int(s.get("log_backups", 5))
        self.services: dict[str, ServiceState] = {}
        self._lock = threading.RLock()
        self._monitor: threading.Thread | None = None
        self._stop_evt = threading.Event()
        self.listeners: list[Callable[[dict], None]] = []

    # ---------- registry ----------
    def register(self, spec: ServiceSpec) -> None:
        with self._lock:
            self.services[spec.name] = ServiceState(spec)

    def status(self) -> list[dict]:
        with self._lock:
            return [st.to_dict() for st in self.services.values()]

    def get(self, name: str) -> dict | None:
        with self._lock:
            st = self.services.get(name)
            return st.to_dict() if st else None

    def _notify(self) -> None:
        snap = self.status()
        for cb in list(self.listeners):
            try:
                cb(snap)
            except Exception:
                pass

    # ---------- lifecycle ----------
    def ensure(self, name: str) -> dict:
        """Start a service if it is not running. Returns its status dict."""
        with self._lock:
            st = self.services[name]
            st.wanted = True
            if st.proc and st.proc.poll() is None:
                return st.to_dict()
            if st.state == "failed":
                return st.to_dict()
            self._spawn(st)
            self._start_monitor()
        self._wait_healthy(name)
        self._notify()
        return self.get(name)

    def _spawn(self, st: ServiceState) -> None:
        spec = st.spec
        if spec.cwd is not None and not Path(spec.cwd).is_dir():
            st.state, st.detail = "missing", f"{spec.cwd} not found"
            return
        port = 0
        st.port_moved = False
        if spec.preferred_port:
            port, moved = free_port(spec.preferred_port)
            st.port, st.port_moved = port, moved
            if moved:
                st.detail = f"port {spec.preferred_port} busy; using {port}"
                log.info("%s: %s", spec.name, st.detail)
        lp = logs.service_log_path(spec.name)
        logs.rotate_file(lp, self.log_max_bytes, self.log_backups)
        if st.log_handle:
            try:
                st.log_handle.close()
            except Exception:
                pass
        st.log_handle = open(lp, "ab")
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", **spec.env)
        env.pop("RH_LIVE", None)
        try:
            st.proc = subprocess.Popen(spec.cmd(port), cwd=str(spec.cwd) if spec.cwd else None, env=env,
                                       stdout=st.log_handle, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                       start_new_session=True)
        except Exception as e:
            st.state, st.detail = "failed", f"could not start: {e}"
            log.error("%s: %s", spec.name, st.detail)
            return
        st.started_at = time.time()
        st.state = "starting"
        if not st.port_moved:
            st.detail = ""
        log.info("%s started pid=%s port=%s", spec.name, st.proc.pid, port or "-")

    def _healthy(self, st: ServiceState) -> bool:
        if not st.proc or st.proc.poll() is not None:
            return False
        if st.spec.health_path and st.port:
            return http_ok(f"http://{HOST}:{st.port}{st.spec.health_path}")
        return True

    def _wait_healthy(self, name: str, timeout: float | None = None) -> None:
        st = self.services[name]
        deadline = time.time() + (timeout if timeout is not None else st.spec.startup_timeout)
        while time.time() < deadline:
            with self._lock:
                if st.state in ("failed", "missing"):
                    return
                if st.proc and st.proc.poll() is not None:
                    st.state, st.detail = "crashed", f"exited with code {st.proc.returncode} during startup"
                    return
                if self._healthy(st):
                    st.state = "running"
                    return
            time.sleep(0.15)

    def stop(self, name: str) -> None:
        with self._lock:
            st = self.services.get(name)
            if not st:
                return
            st.wanted = False
            self._terminate(st)
            st.state = "stopped"
        self._notify()

    def _terminate(self, st: ServiceState, grace: float = 5.0) -> None:
        p = st.proc
        if p and p.poll() is None:
            try:
                os.killpg(p.pid, signal.SIGTERM)
            except OSError:
                pass
            try:
                p.wait(timeout=grace)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except OSError:
                    pass
                try:
                    p.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    pass
            log.info("%s stopped", st.spec.name)
        if st.log_handle:
            try:
                st.log_handle.close()
            except Exception:
                pass
            st.log_handle = None
        st.proc = None

    def stop_all(self) -> None:
        self._stop_evt.set()
        with self._lock:
            for st in self.services.values():
                st.wanted = False
                self._terminate(st)
                st.state = "stopped"
        if self._monitor and self._monitor.is_alive():
            self._monitor.join(timeout=3)
        self._notify()

    def reset_failed(self, name: str) -> None:
        with self._lock:
            st = self.services[name]
            if st.state == "failed":
                st.state, st.detail, st.restarts = "stopped", "", []

    # ---------- monitor ----------
    def _start_monitor(self) -> None:
        if self._monitor and self._monitor.is_alive():
            return
        self._stop_evt.clear()
        self._monitor = threading.Thread(target=self._run_monitor, name="jh-supervisor", daemon=True)
        self._monitor.start()

    def _run_monitor(self) -> None:
        while not self._stop_evt.wait(self.interval):
            try:
                self.check_once()
            except Exception as e:
                log.exception("monitor error: %s", e)

    def check_once(self) -> None:
        changed = False
        with self._lock:
            now = time.time()
            for st in self.services.values():
                if not st.wanted or st.state in ("failed", "missing", "stopped"):
                    continue
                alive = st.proc is not None and st.proc.poll() is None
                if alive:
                    if st.state == "starting" and self._healthy(st):
                        st.state = "running"
                        changed = True
                    elif st.state == "running" and st.spec.health_path and st.port and \
                            not http_ok(f"http://{HOST}:{st.port}{st.spec.health_path}"):
                        st.detail = "health check failed"
                        changed = True
                    elif st.state == "running" and st.detail == "health check failed":
                        st.detail = ""
                        changed = True
                    continue
                # crashed
                code = st.proc.returncode if st.proc else None
                st.restarts = [t for t in st.restarts if now - t < self.restart_window]
                if len(st.restarts) >= self.restart_limit:
                    st.state = "failed"
                    st.detail = f"crashed (exit {code}); restart limit {self.restart_limit} per {int(self.restart_window)}s reached"
                    st.wanted = False
                    log.error("%s: %s", st.spec.name, st.detail)
                else:
                    st.restarts.append(now)
                    log.warning("%s crashed (exit %s); restart %d/%d", st.spec.name, code, len(st.restarts), self.restart_limit)
                    self._spawn(st)
                    if st.state == "starting":
                        st.detail = f"restarted after crash (exit {code}), {len(st.restarts)}/{self.restart_limit}"
                changed = True
        if changed:
            self._notify()


class InstanceLock:
    """Exclusive lock so only one JuniorHome native app runs per profile."""

    def __init__(self, path: Path | None = None):
        self.path = Path(path) if path else paths.runtime_dir() / "juniorhome.lock"
        self.fd: int | None = None

    def acquire(self) -> bool:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(self.path), os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(fd)
            return False
        os.ftruncate(fd, 0)
        os.write(fd, str(os.getpid()).encode())
        self.fd = fd
        return True

    def owner_pid(self) -> int | None:
        try:
            return int(self.path.read_text().strip() or 0) or None
        except Exception:
            return None

    def release(self) -> None:
        if self.fd is not None:
            try:
                fcntl.flock(self.fd, fcntl.LOCK_UN)
            finally:
                os.close(self.fd)
                self.fd = None


def python_exe() -> str:
    return sys.executable
