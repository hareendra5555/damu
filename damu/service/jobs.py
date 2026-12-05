"""Durable job store (SQLite, WAL) shared by the API process and worker processes."""
from __future__ import annotations

import json
import shutil
import sqlite3
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

TERMINAL = {"succeeded", "failed", "cancelled", "expired"}
STATES = ("queued", "running", *sorted(TERMINAL))

_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    state TEXT NOT NULL,
    stage TEXT,
    options TEXT NOT NULL DEFAULT '{}',
    result_status TEXT,
    error TEXT,
    pid INTEGER,
    created_at REAL NOT NULL,
    started_at REAL,
    finished_at REAL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS jobs_state_created ON jobs(state, created_at);
"""


@dataclass
class Job:
    id: str
    kind: str
    state: str
    stage: str | None
    options: dict
    result_status: str | None
    error: str | None
    pid: int | None
    created_at: float
    started_at: float | None
    finished_at: float | None
    updated_at: float

    @property
    def terminal(self) -> bool:
        return self.state in TERMINAL

    def public(self) -> dict:
        d = asdict(self)
        d.pop("pid")
        d["duration_s"] = round((self.finished_at or time.time()) - self.started_at, 1) if self.started_at else None
        return d


class JobStore:
    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir)
        self.jobs_dir = self.data_dir / "jobs"
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.data_dir / "jobs.sqlite3"
        with self._conn() as c:
            c.executescript(_SCHEMA)

    @contextmanager
    def _conn(self):
        c = sqlite3.connect(self.db_path, timeout=30, isolation_level=None)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA journal_mode=WAL")
        c.execute("PRAGMA busy_timeout=30000")
        try:
            yield c
        finally:
            c.close()

    @staticmethod
    def _row(r: sqlite3.Row | None) -> Job | None:
        if r is None:
            return None
        d = dict(r)
        d["options"] = json.loads(d["options"] or "{}")
        return Job(**d)

    def job_dir(self, job_id: str) -> Path:
        if not (len(job_id) == 32 and all(ch in "0123456789abcdef" for ch in job_id)):
            raise ValueError("invalid job id")
        return self.jobs_dir / job_id

    # -- lifecycle ------------------------------------------------------------------------------
    def create(self, kind: str, options: dict | None = None, job_id: str | None = None) -> Job:
        jid = job_id or uuid.uuid4().hex
        now = time.time()
        with self._conn() as c:
            c.execute("INSERT INTO jobs(id, kind, state, stage, options, created_at, updated_at) "
                      "VALUES (?,?,?,?,?,?,?)", (jid, kind, "queued", "queued", json.dumps(options or {}), now, now))
        self.job_dir(jid).mkdir(parents=True, exist_ok=True)
        return self.get(jid)  # type: ignore[return-value]

    def get(self, job_id: str) -> Job | None:
        with self._conn() as c:
            return self._row(c.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone())

    def recent(self, limit: int = 50) -> list[Job]:
        with self._conn() as c:
            rows = c.execute("SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
        return [j for j in (self._row(r) for r in rows) if j]

    def count(self, *states: str) -> int:
        bad = set(states) - set(STATES)
        if bad or not states:
            raise ValueError(f"unknown job states: {sorted(bad)}")
        placeholders = ",".join("?" * len(states))  # only '?' markers are interpolated; values are bound
        with self._conn() as c:
            q = f"SELECT COUNT(*) FROM jobs WHERE state IN ({placeholders})"  # noqa: S608
            return int(c.execute(q, states).fetchone()[0])

    def counts_by_state(self) -> dict[str, int]:
        with self._conn() as c:
            rows = c.execute("SELECT state, COUNT(*) FROM jobs GROUP BY state").fetchall()
        return {s: 0 for s in STATES} | {r[0]: r[1] for r in rows}

    def claim_next(self) -> Job | None:
        """Atomically move the oldest queued job to running."""
        with self._conn() as c:
            c.execute("BEGIN IMMEDIATE")
            r = c.execute("SELECT id FROM jobs WHERE state='queued' ORDER BY created_at LIMIT 1").fetchone()
            if r is None:
                c.execute("COMMIT")
                return None
            now = time.time()
            c.execute("UPDATE jobs SET state='running', stage='starting', started_at=?, updated_at=? WHERE id=?",
                      (now, now, r["id"]))
            c.execute("COMMIT")
        return self.get(r["id"])

    _UPDATABLE = frozenset({"state", "stage", "result_status", "error", "pid", "started_at", "finished_at"})

    def update(self, job_id: str, **fields) -> None:
        if not fields:
            return
        unknown = set(fields) - self._UPDATABLE
        if unknown:  # column names are interpolated below, so they must come from this whitelist
            raise ValueError(f"cannot update columns {sorted(unknown)}")
        fields["updated_at"] = time.time()
        cols = ", ".join(f"{k}=?" for k in fields)
        with self._conn() as c:
            c.execute(f"UPDATE jobs SET {cols} WHERE id=?", (*fields.values(), job_id))  # noqa: S608

    def finish(self, job_id: str, state: str, *, error: str | None = None, result_status: str | None = None) -> None:
        assert state in TERMINAL
        with self._conn() as c:
            now = time.time()
            # never overwrite an earlier terminal state (e.g. a cancel racing a finishing worker)
            c.execute("UPDATE jobs SET state=?, stage=?, error=COALESCE(?, error), result_status=COALESCE(?, "
                      "result_status), finished_at=?, updated_at=?, pid=NULL WHERE id=? AND state NOT IN "
                      "('succeeded','failed','cancelled','expired')",
                      (state, state, error, result_status, now, now, job_id))

    def recover_interrupted(self) -> int:
        """Jobs left 'running' by a crashed/restarted server are failed, never silently re-run."""
        with self._conn() as c:
            now = time.time()
            n = c.execute("UPDATE jobs SET state='failed', stage='failed', error='interrupted by server restart', "
                          "finished_at=?, updated_at=?, pid=NULL WHERE state='running'", (now, now)).rowcount
        return int(n)

    def expire(self, ttl_s: float) -> list[str]:
        """Delete data of finished jobs older than ttl (results may contain PHI)."""
        cutoff = time.time() - ttl_s
        with self._conn() as c:
            rows = c.execute("SELECT id FROM jobs WHERE state IN ('succeeded','failed','cancelled') AND "
                             "COALESCE(finished_at, created_at) < ?", (cutoff,)).fetchall()
        ids = [r["id"] for r in rows]
        for jid in ids:
            shutil.rmtree(self.job_dir(jid), ignore_errors=True)
            self.update(jid, state="expired", stage="expired")
        return ids

    def delete(self, job_id: str) -> None:
        shutil.rmtree(self.job_dir(job_id), ignore_errors=True)
        with self._conn() as c:
            c.execute("DELETE FROM jobs WHERE id=?", (job_id,))
