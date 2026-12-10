"""HTTP API of the engine service. It uses only the standard library and speaks JSON in and out.

Reference: docs/API.md. A machine-readable description is served at ``/api/v1/openapi.json``.

Security defaults:
- It binds to 127.0.0.1, so only this computer can reach it.
- It accepts browser requests from localhost origins plus the origins given with ``--cors-origin``. It answers
  Chrome's private-network preflight for them, so a page on a hosted preview domain can call the local engine
  when that domain is allowed explicitly.
- With ``--token`` (or ``ORBIS_API_TOKEN``), every route except health and the API description needs
  ``Authorization: Bearer <token>``. World files are then served under a signed path
  (``/files~<signature>/...``). An embedded viewer's own relative requests keep working without the header.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import mimetypes
import os
import re
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from pydantic import ValidationError

from . import API_VERSION, SERVICE_VERSION
from .assistant import EXAMPLES, Assistant
from .jobs import JobQueue
from .schemas import (EXPORT_FORMATS, GENERATION, JOB_MODELS, AssistantRequest, WorldImport, WorldPatch, parse_job)
from .store import Conflict, Invalid, NotFound, TooLarge, UploadStore, WorldStore

PREFIX = f"/api/{API_VERSION}"
MAX_JSON_BYTES = 1 << 20
MIME = {".glb": "model/gltf-binary", ".gltf": "model/gltf+json", ".ply": "application/octet-stream",
        ".splat": "application/octet-stream", ".bin": "application/octet-stream", ".npz": "application/octet-stream",
        ".tscn": "text/plain; charset=utf-8", ".json": "application/json", ".html": "text/html; charset=utf-8",
        ".png": "image/png", ".jpg": "image/jpeg", ".mp4": "video/mp4", ".log": "text/plain; charset=utf-8"}
LOCAL_ORIGIN = re.compile(r"^https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$")
TASKS = ("geometry", "text2image", "inpaint", "segment", "score")
JOB_NEEDS = {"text2world": ("text2image", "geometry", "inpaint"), "image2world": ("geometry",),
             "video2world": ("geometry",), "expand": ("inpaint", "geometry"), "edit": (), "export": (),
             "evaluate": ("score", "segment"), "render_path": ()}
JOB_NOTES = {
    "image2world": "steps=0 needs only the geometry model; steps>0 also needs the inpainting model",
    "edit": "box selection needs no model; a text selection needs the segmentation model; regenerate also needs "
            "the inpainting model",
    "video2world": "also runs structure-from-motion (pycolmap) on the frames",
}


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str, details=None):
        super().__init__(message)
        self.status, self.code, self.message, self.details = status, code, message, details


class Estimator:
    """The engine's own time and cost estimate for a generation request, and its budget check."""

    def __init__(self, config_path: str | None = None):
        self.config_path = config_path
        self._engine = None
        self._lock = threading.Lock()

    def engine(self):
        with self._lock:
            if self._engine is None:
                from ..config import Config
                from ..orchestrator import Engine
                self._engine = Engine(Config.load(self.config_path), log=lambda *a, **k: None)
            return self._engine

    def estimate(self, data: dict):
        from ..budget import TimingCalibration
        eng = self.engine()
        eng.timing = TimingCalibration(Path(eng.cfg.state_dir) / "timings.json")  # pick up newly measured runs
        steps = data.get("steps")
        if data["type"] == "text2world" and steps is None:
            steps = 6
        return eng, eng.estimate(data["type"], steps=int(steps or 0), frames=int(data.get("frames") or 0),
                                 evaluate=data.get("evaluate", True), export=data.get("export", True))

    def __call__(self, data: dict) -> dict:
        eng, est = self.estimate(data)
        eng.guard.check_job("estimate", est)  # raises ComputeBudgetExceeded / SpendingBlocked
        out = est.to_dict(eng.cfg.budget)
        out["basis"] = "model-registry estimates, refined by the timings measured on this machine"
        return out


class OrbisService:
    """Everything behind the API: library, uploads, job queue, estimator and assistant."""

    def __init__(self, home, config_path: str | None = None, cors_origins=(), token: str | None = None,
                 workers: int = 1, max_upload_mb: int = 512, start_worker: bool = True, confirm_seconds: float = 120.0,
                 quiet: bool = False):
        self.home = Path(home).resolve()
        self.home.mkdir(parents=True, exist_ok=True)
        self.config_path = str(Path(config_path).resolve()) if config_path else None
        self.store = WorldStore(self.home)
        self.uploads = UploadStore(self.home, max_upload_mb * 1024 * 1024)
        self.estimator = Estimator(self.config_path)
        self.queue = JobQueue(self.home, self.store, self.uploads, self.config_path, workers, self.estimator)
        self.assistant = Assistant(self.queue, self.store, self.uploads, self.home, confirm_seconds)
        self.cors_origins = [o.rstrip("/") for o in cors_origins]
        self.token = token or None
        self.quiet = quiet
        self.started_at = time.time()
        self._caps = None
        if start_worker:
            self.queue.start()

    # ---- helpers --------------------------------------------------------------------------
    def files_base(self, world_id: str) -> str:
        if not self.token:
            return f"{PREFIX}/worlds/{world_id}/files"
        return f"{PREFIX}/worlds/{world_id}/files~{self.file_signature(world_id)}"

    def file_signature(self, world_id: str) -> str:
        return hmac.new(self.token.encode(), world_id.encode(), hashlib.sha256).hexdigest()[:32]

    def world_view(self, world_id: str) -> dict:
        w = self.store.summary(world_id)
        base = self.files_base(world_id)
        w["files_base"] = base
        w["viewer_urls"] = {k: f"{base}/{v}" for k, v in w.get("viewers", {}).items()}
        for f in w.get("files", []):
            f["url"] = f"{base}/{f['path']}"
        return w

    def capabilities(self) -> dict:
        if self._caps is None:
            from ..orchestrator import license_table
            from ..registry import REGISTRY
            eng = self.estimator.engine()
            hw, cfg = eng.hw, eng.cfg
            tasks = {}
            for task in TASKS:
                try:
                    card, _ = REGISTRY.select(task, cfg.license, hw.device, cfg.prefer.get(task))
                    tasks[task] = {"model": card.name, "source": card.source, "license": card.license,
                                   "ram_gb": card.ram_gb, "params_m": card.params_m}
                except Exception as ex:  # no usable model for this task under the license policy / device
                    tasks[task] = {"model": None, "reason": f"{type(ex).__name__}: {ex}"}
            jobs = {}
            for kind, needs in JOB_NEEDS.items():
                ram = sum((tasks[t] or {}).get("ram_gb") or 0 for t in needs)
                missing = [t for t in needs if not tasks[t].get("model")]
                jobs[kind] = {"needs_models": list(needs), "model_ram_gb": round(ram, 1),
                              "fits_in_ram": ram <= hw.ram_gb * 0.8, "missing_models": missing,
                              "note": JOB_NOTES.get(kind)}
            self._caps = {"hardware": hw.to_dict(), "tasks": tasks, "jobs": jobs, "models": license_table(),
                          "spend": {"allow_paid": cfg.budget.allow_paid, "max_usd_per_job": cfg.budget.max_usd_per_job,
                                    "max_compute_minutes_per_job": cfg.budget.max_compute_minutes_per_job,
                                    "note": "paid providers stay disabled unless the owner authorizes them"}}
        return {"service": {"version": SERVICE_VERSION, "api": PREFIX, "home": str(self.home),
                            "workers": self.queue.workers, "auth": bool(self.token)},
                **self._caps, "export_formats": list(EXPORT_FORMATS),
                "limits": {"max_upload_mb": self.uploads.max_bytes // (1024 * 1024),
                           "max_json_kb": MAX_JSON_BYTES // 1024},
                "assistant": {"planner": "rules", "language_model": None, "examples": EXAMPLES,
                              "note": "understands defined command families; a language-model planner is not "
                                      "connected"}}

    def make_server(self, host: str = "127.0.0.1", port: int = 8787) -> ThreadingHTTPServer:
        handler = type("OrbisHandler", (Handler,), {"service": self})
        srv = ThreadingHTTPServer((host, port), handler)
        srv.daemon_threads = True
        return srv

    def close(self):
        self.queue.shutdown()


ROUTES = [
    ("GET", r"/health", "health"),
    ("GET", r"/capabilities", "capabilities"),
    ("GET", r"/openapi\.json", "openapi"),
    ("POST", r"/uploads", "upload"),
    ("GET", r"/uploads/(?P<uid>u_[^/]+)", "get_upload"),
    ("POST", r"/estimate", "estimate"),
    ("POST", r"/jobs", "create_job"),
    ("GET", r"/jobs", "list_jobs"),
    ("GET", r"/jobs/(?P<jid>j_[^/]+)", "get_job"),
    ("GET", r"/jobs/(?P<jid>j_[^/]+)/log", "job_log"),
    ("POST", r"/jobs/(?P<jid>j_[^/]+)/cancel", "cancel_job"),
    ("GET", r"/worlds", "list_worlds"),
    ("POST", r"/worlds/import", "import_world"),
    ("GET", r"/worlds/(?P<wid>w_[^/~]+)", "get_world"),
    ("PATCH", r"/worlds/(?P<wid>w_[^/~]+)", "patch_world"),
    ("DELETE", r"/worlds/(?P<wid>w_[^/~]+)", "delete_world"),
    ("GET", r"/worlds/(?P<wid>w_[^/~]+)/files(?:~(?P<sig>[0-9a-f]{32}))?/(?P<path>.+)", "world_file"),
    ("POST", r"/assistant", "assistant"),
]
OPEN_ROUTES = {"health", "openapi", "index"}


class Handler(BaseHTTPRequestHandler):
    service: OrbisService = None
    server_version = f"OrbisService/{SERVICE_VERSION}"
    timeout = 120  # seconds a stalled client may hold a connection between reads

    # ---- plumbing -------------------------------------------------------------------------
    def log_message(self, fmt, *args):
        if not self.service.quiet:
            sys.stderr.write(f"[api] {self.address_string()} {fmt % args}\n")

    def do_GET(self):
        self._handle("GET")

    def do_HEAD(self):
        self._handle("HEAD")

    def do_POST(self):
        self._handle("POST")

    def do_PATCH(self):
        self._handle("PATCH")

    def do_DELETE(self):
        self._handle("DELETE")

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.send_header("Access-Control-Allow-Methods", "GET, HEAD, POST, PATCH, DELETE, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type, X-Filename, Range")
        self.send_header("Access-Control-Max-Age", "600")
        if self.headers.get("Access-Control-Request-Private-Network") == "true" and self._origin_allowed():
            self.send_header("Access-Control-Allow-Private-Network", "true")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _origin_allowed(self) -> bool:
        origin = (self.headers.get("Origin") or "").rstrip("/")
        allow = self.service.cors_origins
        return bool(origin) and ("*" in allow or origin in allow or bool(LOCAL_ORIGIN.match(origin)))

    def _cors(self):
        if self._origin_allowed():
            self.send_header("Access-Control-Allow-Origin", self.headers.get("Origin").rstrip("/"))
            self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Expose-Headers", "Content-Length, Content-Range, Accept-Ranges, X-Orbis-Version")

    def _handle(self, method: str):
        try:
            url = urlparse(self.path)
            path = unquote(url.path)
            self.query = parse_qs(url.query)
            if path in ("", "/"):
                return self._json(200, {"name": "Orbis engine service", "version": SERVICE_VERSION, "api": PREFIX,
                                        "openapi": f"{PREFIX}/openapi.json", "docs": "docs/API.md in the repository"})
            if not path.startswith(PREFIX + "/"):
                raise ApiError(404, "not_found", f"no endpoint at {path}; the API lives under {PREFIX}/")
            sub = path[len(PREFIX):]
            matched = False
            for m, rx, name in ROUTES:
                mt = re.fullmatch(rx, sub)
                if not mt:
                    continue
                matched = True
                if m == method or (m == "GET" and method == "HEAD"):
                    self._auth(name, mt.groupdict())
                    return getattr(self, f"r_{name}")(**mt.groupdict())
            if matched:
                raise ApiError(405, "method_not_allowed", f"{method} is not allowed on {path}")
            raise ApiError(404, "not_found", f"no endpoint at {path}")
        except ApiError as e:
            self._error(e.status, e.code, e.message, e.details)
        except ValidationError as e:
            self._error(400, "invalid_request", "the request does not match the schema",
                        [{"field": ".".join(str(x) for x in err.get("loc", ())), "message": err.get("msg")}
                         for err in e.errors()])
        except NotFound as e:
            self._error(404, "not_found", f"not found: {e.args[0] if e.args else ''}")
        except Conflict as e:
            self._error(409, "conflict", str(e))
        except TooLarge as e:
            self._error(413, "too_large", str(e))
        except Invalid as e:
            self._error(400, "invalid", str(e))
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        except Exception as e:  # noqa: BLE001
            from ..budget import ComputeBudgetExceeded, SpendingBlocked
            if isinstance(e, (ComputeBudgetExceeded, SpendingBlocked)):
                return self._error(400, "over_budget", str(e))
            traceback.print_exc()
            self._error(500, "internal", f"{type(e).__name__}: {e}")

    def _auth(self, name: str, params: dict):
        tok = self.service.token
        if not tok or name in OPEN_ROUTES:
            return
        h = self.headers.get("Authorization") or ""
        got = h[7:].strip() if h.lower().startswith("bearer ") else (self.query.get("access_token") or [None])[0]
        if got is not None and hmac.compare_digest(got.encode(), tok.encode()):
            return
        if name == "world_file" and params.get("sig") and hmac.compare_digest(
                params["sig"], self.service.file_signature(params["wid"])):
            return
        raise ApiError(401, "unauthorized", "missing or wrong token: send 'Authorization: Bearer <token>'")

    def _content_length(self) -> int:
        if (self.headers.get("Transfer-Encoding") or "").lower() == "chunked":
            raise ApiError(411, "length_required", "send the body with a Content-Length (chunked bodies are not "
                                                   "supported)")
        raw = (self.headers.get("Content-Length") or "0").strip()
        if not raw.isdigit():
            raise ApiError(400, "invalid_length", f"Content-Length must be a non-negative integer, got {raw!r}")
        return int(raw)

    def _read_json(self):
        n = self._content_length()
        if n > MAX_JSON_BYTES:
            raise ApiError(413, "too_large", f"JSON bodies are limited to {MAX_JSON_BYTES // 1024} KB")
        raw = self.rfile.read(n) if n else b""
        try:
            return json.loads(raw or b"{}")
        except json.JSONDecodeError as e:
            raise ApiError(400, "invalid_json", f"the body is not valid JSON: {e}") from None

    def _json(self, status: int, obj, extra: dict | None = None):
        body = json.dumps(obj, default=str).encode("utf-8")
        self.send_response(status)
        self._cors()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Orbis-Version", SERVICE_VERSION)
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _error(self, status: int, code: str, message: str, details=None):
        err = {"code": code, "message": message}
        if details is not None:
            err["details"] = details
        try:
            self._json(status, {"error": err})
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def _q(self, key: str, default=None):
        return (self.query.get(key) or [default])[0]

    # ---- routes ---------------------------------------------------------------------------
    def r_health(self):
        q = self.service.queue
        return self._json(200, {"status": "ok", "version": SERVICE_VERSION, "uptime_seconds":
                                round(time.time() - self.service.started_at, 1),
                                "jobs": {"queued": len(q.list("queued")), "running": len(q.list("running"))}})

    def r_capabilities(self):
        return self._json(200, self.service.capabilities())

    def r_openapi(self):
        return self._json(200, openapi_document())

    def r_upload(self):
        length = self._content_length()
        if (self.headers.get("Content-Type") or "").startswith("multipart/"):
            raise ApiError(415, "unsupported_media_type", "send the raw file as the request body (not multipart form "
                                                          "data) with ?filename=<name>")
        name = self._q("filename") or self.headers.get("X-Filename")
        rec = self.service.uploads.save_stream(self.rfile, length, name)
        return self._json(201, rec)

    def r_get_upload(self, uid):
        return self._json(200, self.service.uploads.get(uid))

    def r_estimate(self):
        data = parse_job(self._read_json()).model_dump()
        if data["type"] not in GENERATION:
            return self._json(200, {"type": data["type"], "estimate": None, "within_budget": True,
                                    "note": "only generation jobs have engine estimates"})
        from ..budget import ComputeBudgetExceeded, SpendingBlocked
        eng, est = self.service.estimator.estimate(data)
        out = {"type": data["type"], "estimate": est.to_dict(eng.cfg.budget), "within_budget": True}
        try:
            eng.guard.check_job("estimate", est)
        except (ComputeBudgetExceeded, SpendingBlocked) as e:
            out.update(within_budget=False, reason=str(e))
        return self._json(200, out)

    def r_create_job(self):
        job = self.service.queue.submit(self._read_json())
        return self._json(202, job)

    def r_list_jobs(self):
        status = self._q("status")
        limit = int(self._q("limit", "100"))
        return self._json(200, {"jobs": self.service.queue.list(status, limit)})

    def r_get_job(self, jid):
        return self._json(200, self.service.queue.get(jid))

    def r_job_log(self, jid):
        return self._json(200, self.service.queue.log(jid, int(self._q("offset", "0")), int(self._q("limit", "65536"))))

    def r_cancel_job(self, jid):
        return self._json(200, self.service.queue.cancel(jid))

    def r_list_worlds(self):
        include = self._q("all") in ("1", "true", "yes")
        svc = self.service
        out = []
        for rec in svc.store.list(include_inactive=include):
            base = svc.files_base(rec["id"])
            d = svc.store.dir(rec["id"])
            viewers = {}
            if (d / "export" / "web" / "index.html").is_file():
                viewers["splats"] = f"{base}/export/web/index.html"
            if (d / "export" / "viewer.html").is_file():
                viewers["mesh"] = f"{base}/export/viewer.html"
            out.append({**rec, "files_base": base, "viewer_urls": viewers})
        return self._json(200, {"worlds": out})

    def r_import_world(self):
        req = WorldImport.model_validate(self._read_json())
        if req.upload_id:
            up = self.service.uploads.get(req.upload_id)
            if up["media"] != "bundle":
                raise ApiError(400, "invalid", f"upload {up['id']} is a {up['media']}, not a .orbisworld bundle")
            rec = self.service.store.import_bundle(self.service.uploads.path(req.upload_id), req.title)
        else:
            rec = self.service.store.import_dir(req.path, req.title)
        return self._json(201, self.service.world_view(rec["id"]))

    def r_get_world(self, wid):
        return self._json(200, self.service.world_view(wid))

    def r_patch_world(self, wid):
        req = WorldPatch.model_validate(self._read_json())
        fields = {k: v for k, v in req.model_dump().items() if v is not None}
        if not fields:
            raise ApiError(400, "invalid", "nothing to change: send 'title' and/or 'tags'")
        self.service.store.update(wid, **fields)
        return self._json(200, self.service.world_view(wid))

    def r_delete_world(self, wid):
        return self._json(200, self.service.store.delete(wid))

    def r_world_file(self, wid, path, sig=None):
        p = self.service.store.resolve_file(wid, path)
        size = p.stat().st_size
        ctype = MIME.get(p.suffix.lower()) or mimetypes.guess_type(p.name)[0] or "application/octet-stream"
        start, end, status = 0, size - 1, 200
        rng = (self.headers.get("Range") or "").strip()
        m = re.fullmatch(r"bytes=(\d*)-(\d*)", rng) if rng else None
        if m and (m.group(1) or m.group(2)):
            if m.group(1):
                start = int(m.group(1))
                end = min(int(m.group(2)), size - 1) if m.group(2) else size - 1
            else:
                start, end = max(0, size - int(m.group(2))), size - 1
            if start >= size or start > end:
                self.send_response(416)
                self._cors()
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            status = 206
        self.send_response(status)
        self._cors()
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-cache")
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        if self.command == "HEAD":
            return
        with open(p, "rb") as f:
            f.seek(start)
            left = end - start + 1
            while left > 0:
                chunk = f.read(min(1 << 20, left))
                if not chunk:
                    break
                self.wfile.write(chunk)
                left -= len(chunk)

    def r_assistant(self):
        req = AssistantRequest.model_validate(self._read_json())
        return self._json(200, self.service.assistant.handle(req.message, req.session_id, req.upload_id, req.confirm))


def openapi_document() -> dict:
    schemas = {}
    for m in JOB_MODELS + (WorldPatch, WorldImport, AssistantRequest):
        s = m.model_json_schema(ref_template="#/components/schemas/{model}")
        schemas.update(s.pop("$defs", {}))
        schemas[m.__name__] = s
    job = {"oneOf": [{"$ref": f"#/components/schemas/{m.__name__}"} for m in JOB_MODELS],
           "discriminator": {"propertyName": "type"}}
    body = lambda ref: {"required": True, "content": {"application/json": {"schema": ref}}}  # noqa: E731
    ok = lambda text: {"description": text, "content": {"application/json": {"schema": {"type": "object"}}}}  # noqa: E731
    err = {"description": "error: {\"error\": {\"code\", \"message\", \"details\"}}"}
    p = PREFIX
    paths = {
        f"{p}/health": {"get": {"summary": "Service health and queue counts", "responses": {"200": ok("ok")}}},
        f"{p}/capabilities": {"get": {"summary": "Hardware, models per task, which jobs fit, limits, spend policy",
                                      "responses": {"200": ok("capabilities")}}},
        f"{p}/uploads": {"post": {"summary": "Upload an image or video as the raw request body",
                                  "parameters": [{"name": "filename", "in": "query", "required": True,
                                                  "schema": {"type": "string"}}],
                                  "requestBody": {"required": True, "content": {"application/octet-stream": {
                                      "schema": {"type": "string", "format": "binary"}}}},
                                  "responses": {"201": ok("upload record"), "400": err, "413": err}}},
        f"{p}/uploads/{{upload_id}}": {"get": {"summary": "Upload record", "responses": {"200": ok("upload"), "404": err}}},
        f"{p}/estimate": {"post": {"summary": "Engine time/cost estimate and budget check, without starting a job",
                                   "requestBody": body(job), "responses": {"200": ok("estimate"), "400": err}}},
        f"{p}/jobs": {"post": {"summary": "Start a job (generation, expand, edit, export, evaluate, render_path)",
                               "requestBody": body(job), "responses": {"202": ok("job record"), "400": err,
                                                                       "404": err, "409": err}},
                      "get": {"summary": "List jobs, newest first",
                              "parameters": [{"name": "status", "in": "query", "schema": {"type": "string"}},
                                             {"name": "limit", "in": "query", "schema": {"type": "integer"}}],
                              "responses": {"200": ok("{jobs: [...]}")}}},
        f"{p}/jobs/{{job_id}}": {"get": {"summary": "Job record with progress", "responses": {"200": ok("job"),
                                                                                             "404": err}}},
        f"{p}/jobs/{{job_id}}/log": {"get": {"summary": "Job log from a byte offset (poll with next_offset)",
                                             "parameters": [{"name": "offset", "in": "query",
                                                             "schema": {"type": "integer"}}],
                                             "responses": {"200": ok("log chunk")}}},
        f"{p}/jobs/{{job_id}}/cancel": {"post": {"summary": "Cancel a queued or running job",
                                                 "responses": {"200": ok("job"), "409": err}}},
        f"{p}/worlds": {"get": {"summary": "World library, newest first (?all=1 includes failed and cancelled)",
                                "responses": {"200": ok("{worlds: [...]}")}}},
        f"{p}/worlds/import": {"post": {"summary": "Import a world: a folder or .orbisworld file on this machine, or an uploaded .orbisworld bundle",
                                        "requestBody": body({"$ref": "#/components/schemas/WorldImport"}),
                                        "responses": {"201": ok("world"), "400": err}}},
        f"{p}/worlds/{{world_id}}": {
            "get": {"summary": "World details: record, report, stats, quality gate, files, viewer URLs",
                    "responses": {"200": ok("world"), "404": err}},
            "patch": {"summary": "Rename or tag a world", "requestBody": body({"$ref": "#/components/schemas/WorldPatch"}),
                      "responses": {"200": ok("world")}},
            "delete": {"summary": "Move a world to the trash", "responses": {"200": ok("deleted"), "409": err}}},
        f"{p}/worlds/{{world_id}}/files/{{path}}": {"get": {"summary": "Download a world file (supports Range)",
                                                            "responses": {"200": {"description": "file"},
                                                                          "206": {"description": "partial file"},
                                                                          "404": err}}},
        f"{p}/assistant": {"post": {"summary": "Send a message to the Orbis assistant",
                                    "requestBody": body({"$ref": "#/components/schemas/AssistantRequest"}),
                                    "responses": {"200": ok("assistant reply")}}},
    }
    return {"openapi": "3.1.0", "info": {"title": "Orbis engine service", "version": SERVICE_VERSION,
                                         "description": "Local API for the Orbis world engine. See docs/API.md."},
            "paths": paths, "components": {"schemas": schemas,
                                           "securitySchemes": {"bearer": {"type": "http", "scheme": "bearer"}}}}


def serve(home=None, config_path=None, host="127.0.0.1", port=8787, cors_origins=(), token=None, workers=1,
          max_upload_mb=512) -> int:
    home = Path(home or os.environ.get("ORBIS_HOME") or ".orbis/service")
    token = token or os.environ.get("ORBIS_API_TOKEN") or None
    svc = OrbisService(home, config_path, cors_origins, token, workers, max_upload_mb)
    srv = svc.make_server(host, port)
    url = f"http://{host}:{srv.server_address[1]}"
    print(f"Orbis engine service {SERVICE_VERSION} on {url}{PREFIX}  (data: {svc.home})", flush=True)
    if host not in ("127.0.0.1", "localhost", "::1") and not token:
        print("WARNING: listening beyond this computer without a token: anyone who can reach this address can use "
              "the engine. Pass --token or set ORBIS_API_TOKEN.", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        svc.close()
    return 0
