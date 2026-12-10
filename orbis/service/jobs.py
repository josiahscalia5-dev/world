"""Persistent job queue for the engine service.

Jobs are JSON records under ``<home>/jobs/``. Supervisor threads (one by default) take the oldest queued job and
run it in a separate worker process, ``python -m orbis.service.worker``. Engine jobs are CPU- and memory-heavy, a
crash or an out-of-memory error must not take the API down, and cancelling must really stop the work. A worker
process also hands all model memory back to the system when its job ends.

Job states: queued -> running -> succeeded | failed | cancelled. If the service stops while a job runs, the job is
marked failed ("interrupted") at the next start, and queued jobs stay queued.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from .schemas import GENERATION, IN_PLACE, WORLD_CREATING, parse_job
from .store import ID_RE, Conflict, Invalid, NotFound, UploadStore, WorldStore, check_id, new_id, read_json, write_json

TERMINAL = {"succeeded", "failed", "cancelled"}
LOG_TAIL_BYTES = 256 * 1024


class JobQueue:
    def __init__(self, home, store: WorldStore, uploads: UploadStore, config_path: str | None = None,
                 workers: int = 1, estimator=None, python: str | None = None, poll_seconds: float = 0.25):
        self.home = Path(home)
        self.root = self.home / "jobs"
        self.root.mkdir(parents=True, exist_ok=True)
        self.store, self.uploads = store, uploads
        self.config_path = str(config_path) if config_path else None
        self.workers = max(1, int(workers))
        self.estimator = estimator  # callable(request dict) -> estimate dict; raises if over budget
        self.python = python or sys.executable
        self.poll_seconds = poll_seconds
        self._lock = threading.RLock()
        self._procs: dict[str, subprocess.Popen] = {}
        self._cancel: set[str] = set()
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._threads: list[threading.Thread] = []
        self._recover()

    # ---- paths -------------------------------------------------------------------------
    def _path(self, job_id: str) -> Path:
        return self.root / f"{check_id(job_id, 'j')}.json"

    def log_path(self, job_id: str) -> Path:
        return self.root / f"{check_id(job_id, 'j')}.log"

    def _result_path(self, job_id: str) -> Path:
        return self.root / f"{check_id(job_id, 'j')}.result.json"

    def _all(self) -> list[dict]:
        out = []
        for p in self.root.glob("j_*.json"):
            if ID_RE.match(p.stem):
                j = read_json(p)
                if j:
                    out.append(j)
        return out

    # ---- startup recovery ------------------------------------------------------------------
    def _recover(self):
        for job in self._all():
            if job.get("status") == "running":
                job.update(status="failed", finished_at=time.time(),
                           error="interrupted: the service stopped while this job was running")
                write_json(self._path(job["id"]), job)
                self._mark_world(job)

    # ---- submit ------------------------------------------------------------------------
    def submit(self, request) -> dict:
        model = parse_job(request)
        data = model.model_dump()
        kind = data["type"]
        source = None
        if kind in ("image2world", "video2world"):
            source = self.uploads.get(data["upload_id"])
            want = "image" if kind == "image2world" else "video"
            if source["media"] != want:
                raise Invalid(f"upload {source['id']} is a {source['media']}, but {kind} needs a {want}")
        if kind in ("expand", "edit") or kind in IN_PLACE:
            source = self.store.record(data["world_id"])
            if source.get("status") != "ready":
                raise Conflict(f"world {data['world_id']} is {source.get('status')}; it must be ready")
        estimate = self.estimator(data) if (self.estimator is not None and kind in GENERATION) else None
        job_id = new_id("j")
        while self._path(job_id).exists():
            job_id = new_id("j")
        target = data.get("world_id")
        parent = data.get("world_id") if kind in ("expand", "edit") else None
        if kind in WORLD_CREATING:
            rec = self.store.create(kind, data.get("title") or _default_title(data, source), inputs=_inputs(data),
                                    parent_id=parent, job_id=job_id)
            target = rec["id"]
        now = time.time()
        job = {"id": job_id, "type": kind, "status": "queued", "request": data, "world_id": target,
               "parent_world_id": parent, "created_at": now, "started_at": None, "finished_at": None,
               "estimate": estimate, "result": None, "error": None, "pid": None, "exit_code": None}
        write_json(self._path(job_id), job)
        self._wake.set()
        return self.get(job_id)

    # ---- read --------------------------------------------------------------------------
    def get(self, job_id: str) -> dict:
        job = read_json(self._path(job_id))
        if job is None:
            raise NotFound(job_id)
        job["progress"] = self._progress(job)
        return job

    def list(self, status: str | None = None, limit: int = 100) -> list[dict]:
        jobs = [j for j in self._all() if status is None or j.get("status") == status]
        jobs.sort(key=lambda j: j.get("created_at", 0), reverse=True)
        out = []
        for j in jobs[:max(1, limit)]:
            j["progress"] = self._progress(j, read_log=j.get("status") == "running")
            out.append(j)
        return out

    def log(self, job_id: str, offset: int = 0, limit: int = 64 * 1024) -> dict:
        self.get(job_id)
        p = self.log_path(job_id)
        size = p.stat().st_size if p.exists() else 0
        offset = max(0, min(int(offset), size))
        data = b""
        if size > offset:
            with open(p, "rb") as f:
                f.seek(offset)
                data = f.read(max(1, min(int(limit), 1024 * 1024)))
        return {"job_id": job_id, "offset": offset, "next_offset": offset + len(data), "size": size,
                "text": data.decode("utf-8", "replace")}

    def _progress(self, job: dict, read_log: bool = True) -> dict:
        started, done, current = [], [], None
        p = self.root / f"{job['id']}.log"
        if read_log and p.exists():
            with open(p, "rb") as f:
                size = f.seek(0, 2)
                f.seek(max(0, size - LOG_TAIL_BYTES))
                text = f.read().decode("utf-8", "replace")
            for line in text.splitlines():
                if line.startswith("[stage-start] "):
                    started.append(line[14:].strip())
                elif line.startswith("[stage] ") and ":" in line:
                    done.append(line[8:].rsplit(":", 1)[0].strip())
            pending = list(started)
            for name in done:
                if name in pending:
                    pending.remove(name)
            current = pending[-1] if pending else None
        t0, t1 = job.get("started_at"), job.get("finished_at") or time.time()
        elapsed = (t1 - t0) if t0 else 0.0
        est = (job.get("estimate") or {}).get("total_seconds")
        status = job.get("status")
        if status == "succeeded":
            frac = 1.0
        elif status == "running" and est:
            frac = round(min(0.99, elapsed / max(est, 1e-6)), 3)
        else:
            frac = None
        return {"stage": current if status == "running" else None, "stages_done": done,
                "elapsed_seconds": round(elapsed, 1), "estimated_seconds": est, "fraction": frac,
                "fraction_basis": "elapsed time against the engine's cost estimate" if frac is not None and
                status == "running" else None}

    # ---- cancel ------------------------------------------------------------------------
    def cancel(self, job_id: str, wait_seconds: float = 15.0) -> dict:
        with self._lock:
            job = read_json(self._path(job_id))
            if job is None:
                raise NotFound(job_id)
            if job["status"] in TERMINAL:
                raise Conflict(f"job {job_id} is already {job['status']}")
            if job["status"] == "queued":
                job.update(status="cancelled", finished_at=time.time(), error="cancelled before it started")
                write_json(self._path(job_id), job)
                self._mark_world(job)
                return self.get(job_id)
            self._cancel.add(job_id)
        deadline = time.time() + wait_seconds
        while time.time() < deadline:
            j = read_json(self._path(job_id))
            if j and j["status"] in TERMINAL:
                break
            time.sleep(0.1)
        return self.get(job_id)

    # ---- run ---------------------------------------------------------------------------
    def start(self):
        if self._threads:
            return
        for i in range(self.workers):
            t = threading.Thread(target=self._loop, name=f"orbis-job-supervisor-{i}", daemon=True)
            t.start()
            self._threads.append(t)

    def shutdown(self, kill_running: bool = True, timeout: float = 15.0):
        self._stop.set()
        self._wake.set()
        if kill_running:
            with self._lock:
                running = list(self._procs)
                self._cancel.update(running)
        for t in self._threads:
            t.join(timeout)
        self._threads = []

    def _claim_next(self) -> dict | None:
        with self._lock:
            queued = [j for j in self._all() if j.get("status") == "queued"]
            if not queued:
                return None
            job = min(queued, key=lambda j: j.get("created_at", 0))
            job.update(status="running", started_at=time.time())
            write_json(self._path(job["id"]), job)
            return job

    def _loop(self):
        while not self._stop.is_set():
            job = self._claim_next()
            if job is None:
                self._wake.wait(1.0)
                self._wake.clear()
                continue
            try:
                self._run(job)
            except Exception as ex:  # the supervisor itself must never die
                self._finalize(job["id"], None, {"status": "error", "error": f"supervisor error: {ex}"})

    def _run(self, job: dict):
        jid = job["id"]
        cmd = [self.python, "-u", "-m", "orbis.service.worker", "--job", str(self._path(jid)),
               "--home", str(self.home)]
        if self.config_path:
            cmd += ["--config", self.config_path]
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
        kw = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
        with open(self.log_path(jid), "ab") as logf:
            proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env, **kw)
        with self._lock:
            self._procs[jid] = proc
            cur = read_json(self._path(jid)) or job
            cur["pid"] = proc.pid
            write_json(self._path(jid), cur)
        killed = False
        while proc.poll() is None:
            if jid in self._cancel and not killed:
                _kill_tree(proc)
                killed = True
            time.sleep(self.poll_seconds)
        self._finalize(jid, proc.returncode, read_json(self._result_path(jid)))

    def _finalize(self, job_id: str, exit_code, result: dict | None):
        with self._lock:
            job = read_json(self._path(job_id))
            if job is None:
                return
            self._procs.pop(job_id, None)
            cancelled = job_id in self._cancel
            self._cancel.discard(job_id)
            job["finished_at"] = time.time()
            job["exit_code"] = exit_code
            finished_ok = bool(result and result.get("status") == "ok" and exit_code == 0)
            if cancelled and not finished_ok and self._stop.is_set():
                job.update(status="failed", error="interrupted: the service stopped while this job was running")
            elif cancelled and not finished_ok:
                job.update(status="cancelled", error="cancelled by request")
            elif result and result.get("status") == "ok":
                job.update(status="succeeded", result=result.get("result"), error=None)
            else:
                err = (result or {}).get("error") or f"the worker exited with code {exit_code} without a result; see the job log"
                job.update(status="failed", error=err)
            write_json(self._path(job_id), job)
        self._mark_world(job)

    def _mark_world(self, job: dict):
        wid = job.get("world_id")
        if not wid:
            return
        try:
            if job["type"] in WORLD_CREATING:
                if job["status"] == "succeeded":
                    self.store.update(wid, status="ready", error=None)
                elif job["status"] in ("failed", "cancelled"):
                    self.store.update(wid, status=job["status"], error=job.get("error"))
            elif job["status"] == "succeeded":
                self.store.update(wid, last_job={"id": job["id"], "type": job["type"],
                                                 "finished_at": job.get("finished_at")})
        except NotFound:
            pass


def _kill_tree(proc: subprocess.Popen):
    """Stop a worker and everything it started (ffmpeg, for example)."""
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True, timeout=30)
        else:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
    except Exception:
        pass
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()


def _default_title(data: dict, source: dict | None) -> str:
    kind = data["type"]
    if kind == "text2world":
        return data["prompt"].strip()[:80]
    if kind in ("image2world", "video2world"):
        name = (source or {}).get("filename", "upload")
        return (data.get("prompt") or "").strip()[:80] or f"World from {name}"
    base = (source or {}).get("title", data.get("world_id"))
    if kind == "expand":
        return f"{base} (expanded)"[:200]
    if kind == "edit":
        what = data.get("select") or "box selection"
        return f"{base} ({data['op']} {what})"[:200]
    return base


def _inputs(data: dict) -> dict:
    keep = ("prompt", "upload_id", "steps", "seed", "frames", "op", "select", "box", "translate", "rgb")
    return {k: data[k] for k in keep if k in data and data[k] not in (None, "", [])}
