"""SQLite job store. One row per job; parameters and results are JSON text."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path

JOB_STATES = ("preparing", "queued", "running", "done", "failed", "cancelled", "interrupted")
FINAL_STATES = ("done", "failed", "cancelled", "interrupted")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    params TEXT NOT NULL,
    status TEXT NOT NULL,
    created REAL NOT NULL,
    started REAL,
    finished REAL,
    exit_code INTEGER,
    error TEXT,
    result TEXT,
    cancel_requested INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS jobs_status ON jobs(status, created);
"""


class JobStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(self.path), check_same_thread=False, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(_SCHEMA)

    # ---- helpers ------------------------------------------------------------------------
    def _exec(self, sql: str, args: tuple = (), fetch: str | None = None):
        """Runs one statement under the lock; rows are fetched under the lock too (one shared connection)."""
        with self._lock:
            cur = self._db.execute(sql, args)
            if fetch == "one":
                return cur.fetchone()
            if fetch == "all":
                return cur.fetchall()
            return cur.rowcount

    @staticmethod
    def _row(r: sqlite3.Row | None) -> dict | None:
        if r is None:
            return None
        d = dict(r)
        d["params"] = json.loads(d["params"])
        d["result"] = json.loads(d["result"]) if d["result"] else None
        d["cancel_requested"] = bool(d["cancel_requested"])
        return d

    # ---- API ------------------------------------------------------------------------------
    def create(self, kind: str, params: dict, status: str = "queued") -> dict:
        """New job. Use status='preparing' while its inputs are written, then enqueue() it."""
        if status not in ("preparing", "queued"):
            raise ValueError(status)
        job_id = f"{kind}-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}"
        self._exec("INSERT INTO jobs (id, kind, params, status, created) VALUES (?, ?, ?, ?, ?)",
                   (job_id, kind, json.dumps(params), status, time.time()))
        return self.get(job_id)

    def enqueue(self, job_id: str) -> None:
        self._exec("UPDATE jobs SET status = 'queued' WHERE id = ? AND status = 'preparing'", (job_id,))

    def delete(self, job_id: str) -> None:
        self._exec("DELETE FROM jobs WHERE id = ?", (job_id,))

    def get(self, job_id: str) -> dict | None:
        return self._row(self._exec("SELECT * FROM jobs WHERE id = ?", (job_id,), "one"))

    def list(self, status: str | None = None, limit: int = 50) -> list[dict]:
        limit = max(1, min(int(limit), 500))
        if status:
            rows = self._exec("SELECT * FROM jobs WHERE status = ? ORDER BY created DESC LIMIT ?", (status, limit), "all")
        else:
            rows = self._exec("SELECT * FROM jobs ORDER BY created DESC LIMIT ?", (limit,), "all")
        return [self._row(r) for r in rows]

    def claim_next(self) -> dict | None:
        """Atomically moves the oldest queued job to running and returns it (None if the queue is empty)."""
        with self._lock:
            r = self._db.execute("SELECT id FROM jobs WHERE status = 'queued' ORDER BY created LIMIT 1").fetchone()
            if r is None:
                return None
            cur = self._db.execute("UPDATE jobs SET status = 'running', started = ? WHERE id = ? AND status = 'queued'",
                                   (time.time(), r["id"]))
            if cur.rowcount != 1:
                return None
        return self.get(r["id"])

    def finish(self, job_id: str, status: str, exit_code: int | None = None, error: str | None = None,
               result: dict | None = None) -> None:
        if status not in FINAL_STATES:
            raise ValueError(status)
        self._exec("UPDATE jobs SET status = ?, finished = ?, exit_code = ?, error = ?, result = ? WHERE id = ?",
                   (status, time.time(), exit_code, error, json.dumps(result, default=str) if result else None, job_id))

    def request_cancel(self, job_id: str) -> dict | None:
        """A queued job is cancelled at once; a running one is flagged and the worker stops it."""
        with self._lock:
            self._db.execute("UPDATE jobs SET status = 'cancelled', finished = ?, cancel_requested = 1 "
                             "WHERE id = ? AND status IN ('queued', 'preparing')", (time.time(), job_id))
            self._db.execute("UPDATE jobs SET cancel_requested = 1 WHERE id = ? AND status = 'running'", (job_id,))
        return self.get(job_id)

    def recover(self) -> int:
        """At start-up, a job left 'running' by a stopped server cannot be resumed: mark it interrupted."""
        cur = self._exec("UPDATE jobs SET status = 'interrupted', finished = ?, "
                         "error = 'the service stopped while this job was running' WHERE status = 'running'",
                         (time.time(),))
        n = cur
        cur = self._exec("UPDATE jobs SET status = 'failed', finished = ?, "
                         "error = 'the service stopped while this job was being prepared' WHERE status = 'preparing'",
                         (time.time(),))
        return n + cur

    def counts(self) -> dict:
        rows = self._exec("SELECT status, COUNT(*) AS n FROM jobs GROUP BY status", (), "all")
        return {r["status"]: r["n"] for r in rows}

    def close(self) -> None:
        with self._lock:
            self._db.close()
