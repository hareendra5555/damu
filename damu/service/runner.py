"""Dispatcher: runs queued jobs in spawned processes with a concurrency limit and a hard timeout."""
from __future__ import annotations

import logging
import multiprocessing as mp
import threading
import time

from damu.config import Settings
from damu.service.jobs import JobStore
from damu.service.worker import run_job

log = logging.getLogger("damu.runner")


class Runner:
    def __init__(self, store: JobStore, settings: Settings, poll_s: float = 0.5, job_timeout_s: float | None = None):
        self.store = store
        self.settings = settings
        self.job_timeout_s = float(job_timeout_s if job_timeout_s is not None else settings.job_timeout_s)
        self.poll_s = poll_s
        self._ctx = mp.get_context("spawn")
        self._procs: dict[str, tuple[mp.process.BaseProcess, float]] = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_expire = 0.0
        self.heartbeat = 0.0
        self.durations: list[float] = []  # recent successful job durations, for metrics

    # -- lifecycle ----------------------------------------------------------------------------
    def start(self) -> None:
        n = self.store.recover_interrupted()
        if n:
            log.warning("marked %d interrupted job(s) as failed", n)
        self._thread = threading.Thread(target=self._loop, name="damu-dispatcher", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 10.0) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout)
        with self._lock:
            for jid, (p, _) in list(self._procs.items()):
                self._kill(p)
                self.store.finish(jid, "failed", error="server shutting down")
            self._procs.clear()

    @property
    def alive(self) -> bool:
        return bool(self._thread and self._thread.is_alive() and time.time() - self.heartbeat < 30)

    @property
    def running(self) -> int:
        with self._lock:
            return len(self._procs)

    # -- control ------------------------------------------------------------------------------
    def cancel(self, job_id: str) -> bool:
        with self._lock:
            entry = self._procs.pop(job_id, None)
        if entry:
            self._kill(entry[0])
        job = self.store.get(job_id)
        if job and not job.terminal:
            self.store.finish(job_id, "cancelled", error="cancelled by user")
            return True
        return entry is not None

    # -- loop ---------------------------------------------------------------------------------
    def _loop(self) -> None:
        while not self._stop.is_set():
            self.heartbeat = time.time()
            try:
                self._reap()
                self._dispatch()
                if time.time() - self._last_expire > 60:
                    expired = self.store.expire(self.settings.job_ttl_hours * 3600)
                    if expired:
                        log.info("expired %d job(s)", len(expired))
                    self._last_expire = time.time()
            except Exception:  # the dispatcher must never die
                log.exception("dispatcher iteration failed")
            self._stop.wait(self.poll_s)

    def _dispatch(self) -> None:
        settings_dict = self.settings.model_dump(mode="json", exclude={"api_keys"})
        while self.running < self.settings.max_concurrent_jobs:
            job = self.store.claim_next()
            if job is None:
                return
            p = self._ctx.Process(target=run_job, args=(job.id, settings_dict), name=f"damu-job-{job.id[:8]}",
                                  daemon=True)
            p.start()
            self.store.update(job.id, pid=p.pid)
            with self._lock:
                self._procs[job.id] = (p, time.time())
            log.info("dispatched job %s (pid %s)", job.id, p.pid)

    def _reap(self) -> None:
        now = time.time()
        with self._lock:
            items = list(self._procs.items())
        for jid, (p, t0) in items:
            if not p.is_alive():
                p.join(1)
                job = self.store.get(jid)
                if job and not job.terminal:
                    self.store.finish(jid, "failed", error=f"worker exited unexpectedly (exit code {p.exitcode})")
                elif job and job.state == "succeeded":
                    self.durations = (self.durations + [now - t0])[-200:]
                with self._lock:
                    self._procs.pop(jid, None)
            elif now - t0 > self.job_timeout_s:
                log.warning("job %s exceeded %ss; terminating", jid, self.job_timeout_s)
                self._kill(p)
                self.store.finish(jid, "failed", error=f"timed out after {self.job_timeout_s:g} s")
                with self._lock:
                    self._procs.pop(jid, None)

    @staticmethod
    def _kill(p: mp.process.BaseProcess) -> None:
        if p.is_alive():
            p.terminate()
            p.join(5)
            if p.is_alive():
                p.kill()
                p.join(2)
