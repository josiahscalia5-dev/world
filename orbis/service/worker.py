"""Background worker: runs queued jobs one at a time (or N at a time) as separate processes."""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable

from .jobs import build_command, summarize_report
from .store import JobStore

CommandBuilder = Callable[[str, dict, Path], list[str]]


class Worker:
    """Polls the store, claims queued jobs and runs each one's command with its log in ``<job_dir>/log.txt``.

    A job is ``done`` when the process exits 0 and its report says ``ok`` (or ``dry-run``), ``failed`` otherwise,
    ``cancelled`` when a cancel request stopped it. A failed quality gate is still ``done``: the gate verdict is
    in the result (``gate_pass``), exactly as the CLI reports it, so a client can decide what to show.
    """

    def __init__(self, store: JobStore, jobs_dir: str | Path, concurrency: int = 1,
                 command: CommandBuilder | None = None, config: str | None = None, poll: float = 0.5,
                 timeout_s: float | None = None, env: dict | None = None, postprocess: bool = True):
        self.store = store
        self.jobs_dir = Path(jobs_dir)
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.concurrency = max(1, int(concurrency))
        self.command = command or (lambda kind, params, job_dir: build_command(kind, params, job_dir, config))
        self.poll = poll
        self.timeout_s = timeout_s
        self.env = env
        self.postprocess = postprocess
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._procs: dict[str, subprocess.Popen] = {}
        self._procs_lock = threading.Lock()

    # ---- paths ----------------------------------------------------------------------------
    def job_dir(self, job_id: str) -> Path:
        return self.jobs_dir / job_id

    def prepare(self, job: dict, uploads: dict[str, bytes]) -> None:
        """Writes the job's uploaded inputs before it is queued for the worker."""
        d = self.job_dir(job["id"])
        (d / "input").mkdir(parents=True, exist_ok=True)
        for name, data in uploads.items():
            (d / "input" / Path(name).name).write_bytes(data)
        (d / "request.json").write_text(json.dumps({"kind": job["kind"], "params": job["params"]}, indent=1))

    # ---- lifecycle --------------------------------------------------------------------------
    def start(self) -> None:
        for i in range(self.concurrency):
            t = threading.Thread(target=self._loop, name=f"orbis-worker-{i}", daemon=True)
            t.start()
            self._threads.append(t)

    def stop(self, kill_running: bool = True, timeout: float = 10.0) -> None:
        self._stop.set()
        if kill_running:
            with self._procs_lock:
                procs = list(self._procs.items())
            for _, p in procs:
                _terminate(p)
        for t in self._threads:
            t.join(timeout)

    def _loop(self) -> None:
        while not self._stop.is_set():
            job = self.store.claim_next()
            if job is None:
                self._stop.wait(self.poll)
                continue
            try:
                self.run_job(job)
            except Exception as ex:  # never let one job kill the worker thread
                self.store.finish(job["id"], "failed", error=f"worker error: {type(ex).__name__}: {ex}")

    # ---- one job ----------------------------------------------------------------------------
    def run_job(self, job: dict) -> str:
        d = self.job_dir(job["id"])
        d.mkdir(parents=True, exist_ok=True)
        cmd = self.command(job["kind"], job["params"], d)
        (d / "command.json").write_text(json.dumps(cmd))
        t0 = time.time()
        with open(d / "log.txt", "ab") as log:
            env = dict(os.environ if self.env is None else self.env)
            env.setdefault("PYTHONUNBUFFERED", "1")
            kw = {"start_new_session": True} if os.name == "posix" else {
                "creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)}
            p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                 cwd=str(d), env=env, **kw)
            with self._procs_lock:
                self._procs[job["id"]] = p
            cancelled = timed_out = False
            try:
                while p.poll() is None:
                    if self._stop.is_set():
                        _terminate(p)
                        break
                    cur = self.store.get(job["id"])
                    if cur and cur["cancel_requested"]:
                        cancelled = True
                        _terminate(p)
                        break
                    if self.timeout_s and time.time() - t0 > self.timeout_s:
                        timed_out = True
                        _terminate(p)
                        break
                    time.sleep(self.poll)
                code = p.wait()
            finally:
                with self._procs_lock:
                    self._procs.pop(job["id"], None)
        report = _read_report(d / "world" / "report.json")
        result = summarize_report(report) if report else {}
        result["wall_seconds"] = round(time.time() - t0, 1)
        if self._stop.is_set() and not cancelled:
            status, err = "interrupted", "the service stopped while this job was running"
        elif cancelled:
            status, err = "cancelled", "cancelled on request"
        elif timed_out:
            status, err = "failed", f"stopped after the {self.timeout_s:.0f} s time limit"
        elif code == 0 and report.get("status") in ("ok", "dry-run"):
            status, err = "done", None
            if report.get("status") == "ok" and self.postprocess:
                result["postprocess"] = postprocess_job(d / "world")
        else:
            status = "failed"
            err = report.get("error") or _tail(d / "log.txt") or f"process exited with code {code}"
        self.store.finish(job["id"], status, exit_code=code, error=err, result=result)
        return status

    def delete_files(self, job_id: str) -> bool:
        d = self.job_dir(job_id)
        if d.is_dir() and d.parent == self.jobs_dir:
            shutil.rmtree(d)
            return True
        return False


def postprocess_job(out: Path) -> dict:
    """After a successful job: lighting from the panorama (+ lit GLB), the navigation grid and a world bundle.

    Each step is independent and optional: a missing input skips it, an error is recorded, and none of them
    can fail the job, because the world itself is already complete.
    """
    rep: dict = {}
    export, world = out / "export", out / "world"
    try:
        if (export / "panorama.png").is_file():
            from ..lighting import add_light_to_glb, estimate_lighting
            from ..lighting.estimate import load_panorama
            est = estimate_lighting(load_panorama(export / "panorama.png")).to_dict()
            (export / "lighting.json").write_text(json.dumps(est, indent=1))
            rep["lighting"] = {"key_kind": est["key_kind"], "file": "export/lighting.json"}
            if (export / "world.glb").is_file():
                add_light_to_glb(export / "world.glb", export / "world_lit.glb", est)
                rep["lighting"]["lit_glb"] = "export/world_lit.glb"
        else:
            rep["lighting"] = {"skipped": "no export/panorama.png"}
    except Exception as ex:
        rep["lighting"] = {"error": f"{type(ex).__name__}: {ex}"}
    try:
        if (world / "mesh.npz").is_file():
            from ..navigation.navgrid import build_navgrid, load_world_mesh
            g = build_navgrid(*load_world_mesh(world))
            export.mkdir(exist_ok=True)
            g.save(export / "navgrid.json")
            rep["navigation"] = {"file": "export/navgrid.json", **g.stats()}
        else:
            rep["navigation"] = {"skipped": "no world/mesh.npz"}
    except Exception as ex:
        rep["navigation"] = {"error": f"{type(ex).__name__}: {ex}"}
    try:
        if (world / "world.json").is_file():
            from ..bundle import pack_world
            m = pack_world(world, out / "world.orbisworld")
            rep["bundle"] = {"file": "world.orbisworld", "bytes": (out / "world.orbisworld").stat().st_size,
                             "files": len(m["files"])}
        else:
            rep["bundle"] = {"skipped": "no world/world.json"}
    except Exception as ex:
        rep["bundle"] = {"error": f"{type(ex).__name__}: {ex}"}
    return rep


def _read_report(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def _tail(path: Path, n: int = 1500) -> str:
    try:
        data = path.read_bytes()[-n:]
    except OSError:
        return ""
    return data.decode("utf-8", "replace").strip()


def _terminate(p: subprocess.Popen, grace: float = 5.0) -> None:
    """Stops the job's whole process group (the engine may start helpers), politely first."""
    if p.poll() is not None:
        return
    try:
        if os.name == "posix":
            os.killpg(p.pid, signal.SIGTERM)
        else:
            p.terminate()
        p.wait(grace)
    except (ProcessLookupError, PermissionError):
        return
    except subprocess.TimeoutExpired:
        try:
            if os.name == "posix":
                os.killpg(p.pid, signal.SIGKILL)
            else:
                p.kill()
        except (ProcessLookupError, PermissionError):
            pass
        p.wait()
