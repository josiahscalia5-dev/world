"""JSON HTTP API over the job store and worker (standard library http.server).

Routes (all JSON unless noted):
  GET  /health                       service status and job counts
  POST /jobs                         submit a job (see jobs.validate_request); 202 with the job
  GET  /jobs?status=&limit=          list jobs, newest first
  GET  /jobs/<id>                    one job
  POST /jobs/<id>/cancel             cancel a queued or running job
  GET  /jobs/<id>/log?tail=N         the job's log as text/plain (last N bytes, default 20000)
  GET  /jobs/<id>/report             the engine's report.json
  GET  /jobs/<id>/files              files the job produced (relative paths and sizes)
  GET  /jobs/<id>/files/<path>       download one produced file
  DELETE /jobs/<id>                  delete a finished job and its files

When a token is configured, every route except /health needs ``Authorization: Bearer <token>``.
"""

from __future__ import annotations

import hmac
import json
import mimetypes
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from .jobs import ValidationError, validate_request
from .store import FINAL_STATES, JobStore
from .worker import Worker


class OrbisService:
    def __init__(self, store: JobStore, worker: Worker, token: str | None = None,
                 max_body_bytes: int = 256 * 1024 * 1024, max_upload_bytes: int = 200 * 1024 * 1024):
        self.store = store
        self.worker = worker
        self.token = token or None
        self.max_body_bytes = max_body_bytes
        self.max_upload_bytes = max_upload_bytes

    def make_server(self, host: str = "127.0.0.1", port: int = 8700) -> ThreadingHTTPServer:
        service = self

        class Handler(_Handler):
            svc = service

        srv = ThreadingHTTPServer((host, port), Handler)
        srv.daemon_threads = True
        return srv

    def serve_in_thread(self, host: str = "127.0.0.1", port: int = 0):
        srv = self.make_server(host, port)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        return srv, t


def _public(job: dict) -> dict:
    j = dict(job)
    j.pop("cancel_requested", None)
    return j


class _Handler(BaseHTTPRequestHandler):
    svc: OrbisService
    server_version = "OrbisService/0.1"

    def log_message(self, fmt, *args):  # quiet by default; the job logs carry the detail
        pass

    # ---- responses ---------------------------------------------------------------------------
    def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, code: int, obj):
        self._send(code, json.dumps(obj, indent=1, default=str).encode(), "application/json")

    def _err(self, code: int, msg: str):
        self._json(code, {"error": msg})

    def _authorized(self) -> bool:
        if not self.svc.token:
            return True
        got = self.headers.get("Authorization", "")
        return hmac.compare_digest(got.encode(), f"Bearer {self.svc.token}".encode())

    def _route(self):
        u = urlparse(self.path)
        parts = [unquote(p) for p in u.path.split("/") if p]
        return parts, parse_qs(u.query)

    def _job_or_404(self, job_id: str):
        job = self.svc.store.get(job_id)
        if job is None:
            self._err(404, "no such job")
        return job

    # ---- methods ------------------------------------------------------------------------------
    def do_GET(self):
        parts, q = self._route()
        if parts == ["health"]:
            return self._json(200, {"ok": True, "jobs": self.svc.store.counts(),
                                    "concurrency": self.svc.worker.concurrency})
        if not self._authorized():
            return self._err(401, "missing or wrong bearer token")
        if parts == ["jobs"]:
            status = (q.get("status") or [None])[0]
            try:
                limit = int((q.get("limit") or ["50"])[0])
            except ValueError:
                return self._err(400, "limit must be an integer")
            return self._json(200, [_public(j) for j in self.svc.store.list(status, limit)])
        if len(parts) >= 2 and parts[0] == "jobs":
            job = self._job_or_404(parts[1])
            if job is None:
                return
            d = self.svc.worker.job_dir(job["id"])
            if len(parts) == 2:
                return self._json(200, _public(job))
            if parts[2:] == ["log"]:
                try:
                    tail = max(0, min(int((q.get("tail") or ["20000"])[0]), 5_000_000))
                except ValueError:
                    return self._err(400, "tail must be an integer")
                p = d / "log.txt"
                data = p.read_bytes()[-tail:] if p.is_file() else b""
                return self._send(200, data, "text/plain; charset=utf-8")
            if parts[2:] == ["report"]:
                p = d / "world" / "report.json"
                if not p.is_file():
                    return self._err(404, "this job has no report yet")
                return self._send(200, p.read_bytes(), "application/json")
            if parts[2:] == ["files"]:
                root = d / "world"
                files = [{"path": f.relative_to(root).as_posix(), "bytes": f.stat().st_size}
                         for f in sorted(root.rglob("*")) if f.is_file()] if root.is_dir() else []
                return self._json(200, files)
            if len(parts) > 3 and parts[2] == "files":
                return self._send_file(d / "world", parts[3:])
        return self._err(404, "not found")

    do_HEAD = do_GET

    def _send_file(self, root: Path, rel_parts: list[str]):
        if any(p in ("", ".", "..") or "\\" in p or ":" in p for p in rel_parts):
            return self._err(400, "bad file path")
        root = root.resolve()
        target = (root / Path(*rel_parts)).resolve()
        if root not in target.parents or not target.is_file():
            return self._err(404, "no such file")
        ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        if target.suffix in (".html", ".htm", ".svg"):
            ctype = "application/octet-stream"  # never render produced files as pages on this origin
        return self._send(200, target.read_bytes(), ctype,
                          {"Content-Disposition": f'attachment; filename="{target.name}"'})

    def do_POST(self):
        if not self._authorized():
            return self._err(401, "missing or wrong bearer token")
        parts, _ = self._route()
        if parts == ["jobs"]:
            try:
                n = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                return self._err(400, "bad Content-Length")
            if n <= 0:
                return self._err(400, "empty body")
            if n > self.svc.max_body_bytes:
                return self._err(413, f"body is larger than {self.svc.max_body_bytes} bytes")
            try:
                body = json.loads(self.rfile.read(n))
            except ValueError:
                return self._err(400, "the body is not valid JSON")
            try:
                kind, params, uploads = validate_request(body, self.svc.max_upload_bytes)
            except ValidationError as ex:
                return self._err(400, str(ex))
            job = self.svc.store.create(kind, params, status="preparing")
            try:
                self.svc.worker.prepare(job, uploads)
            except OSError as ex:
                self.svc.store.finish(job["id"], "failed", error=f"could not store the inputs: {ex}")
                return self._err(500, "could not store the inputs")
            self.svc.store.enqueue(job["id"])
            return self._json(HTTPStatus.ACCEPTED, _public(self.svc.store.get(job["id"])))
        if len(parts) == 3 and parts[0] == "jobs" and parts[2] == "cancel":
            job = self._job_or_404(parts[1])
            if job is None:
                return
            if job["status"] in FINAL_STATES:
                return self._err(409, f"the job is already {job['status']}")
            return self._json(200, _public(self.svc.store.request_cancel(job["id"])))
        return self._err(404, "not found")

    def do_DELETE(self):
        if not self._authorized():
            return self._err(401, "missing or wrong bearer token")
        parts, _ = self._route()
        if len(parts) == 2 and parts[0] == "jobs":
            job = self._job_or_404(parts[1])
            if job is None:
                return
            if job["status"] not in FINAL_STATES:
                return self._err(409, "cancel the job before deleting it")
            self.svc.worker.delete_files(job["id"])
            self.svc.store.delete(job["id"])
            return self._json(200, {"deleted": job["id"]})
        return self._err(404, "not found")
