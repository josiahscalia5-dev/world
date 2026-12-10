"""World library and upload storage for the engine service.

Layout under the service home folder:

    worlds/<world_id>/record.json   library record: title, kind, status, parent, inputs, tags
    worlds/<world_id>/world/        the saved world (World.save)
    worlds/<world_id>/export/       exports: GLB, PLY, .splat, Godot scene, panorama, web viewers
    worlds/<world_id>/report.json   the engine's job report: estimate, timings, models and licenses, QC
    worlds/<world_id>/qc.json       the latest evaluate job's metrics and gate
    worlds/<world_id>/renders/      camera-path videos
    uploads/<upload_id>/            one uploaded image or video, plus upload.json
    trash/                          deleted worlds; they are moved here, never destroyed

Worlds are copy-on-write: an edit or an expansion writes a new world whose record names its parent. The parent
stays as it was.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import shutil
import threading
import time
from pathlib import Path

ID_RE = re.compile(r"^[a-z]_[0-9]{8}_[0-9]{6}_[0-9a-f]{6}$")
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi"}
BUNDLE_EXT = {".orbisworld"}
LISTED_DIRS = ("export", "renders")
LISTED_FILES = ("report.json", "qc.json", "postprocess.json", "world.orbisworld")


class NotFound(KeyError):
    """No such world, upload, job or file."""


class Invalid(ValueError):
    """The request is well formed but cannot be carried out as asked."""


class Conflict(RuntimeError):
    """The object is in the wrong state for this request."""


class TooLarge(ValueError):
    """An upload exceeds the size limit."""


def new_id(prefix: str) -> str:
    return f"{prefix}_{time.strftime('%Y%m%d_%H%M%S')}_{secrets.token_hex(3)}"


def check_id(value, prefix: str) -> str:
    if not isinstance(value, str) or not ID_RE.match(value) or not value.startswith(prefix + "_"):
        raise NotFound(value)
    return value


def write_json(path: Path, data) -> None:
    """Atomic write: readers see the old file or the new one, never half of it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(4)}.tmp")
    tmp.write_text(json.dumps(data, indent=1, default=str), encoding="utf-8")
    for _ in range(40):  # Windows refuses to replace a file another thread has open for a moment
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.05)
    os.replace(tmp, path)


def read_json(path: Path, default=None):
    for _ in range(40):
        try:
            return json.loads(Path(path).read_text(encoding="utf-8"))
        except FileNotFoundError:
            return default
        except PermissionError:
            time.sleep(0.05)
        except json.JSONDecodeError:
            return default
    return default


def safe_filename(name: str | None, default: str = "upload") -> str:
    base = Path(str(name or "")).name
    base = re.sub(r"[^A-Za-z0-9._-]+", "_", base).lstrip("._")[-100:]
    return base or default


class WorldStore:
    def __init__(self, home):
        self.home = Path(home)
        self.root = self.home / "worlds"
        self.trash = self.home / "trash"
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    # ---- records -----------------------------------------------------------------------
    def dir(self, world_id: str) -> Path:
        return self.root / check_id(world_id, "w")

    def create(self, kind: str, title: str | None, inputs: dict | None = None, parent_id: str | None = None,
               job_id: str | None = None, status: str = "pending") -> dict:
        with self._lock:
            wid = new_id("w")
            while (self.root / wid).exists():
                wid = new_id("w")
            now = time.time()
            rec = {"id": wid, "kind": kind, "title": (title or "").strip()[:200] or "Untitled world",
                   "status": status, "created_at": now, "updated_at": now, "parent_id": parent_id,
                   "job_id": job_id, "inputs": inputs or {}, "tags": [], "error": None}
            write_json(self.dir(wid) / "record.json", rec)
            return rec

    def record(self, world_id: str) -> dict:
        rec = read_json(self.dir(world_id) / "record.json")
        if rec is None:
            raise NotFound(world_id)
        return rec

    def update(self, world_id: str, **fields) -> dict:
        with self._lock:
            rec = self.record(world_id)
            rec.update(fields)
            rec["updated_at"] = time.time()
            write_json(self.dir(world_id) / "record.json", rec)
            return rec

    def list(self, include_inactive: bool = False) -> list[dict]:
        out = []
        for p in self.root.iterdir():
            if p.is_dir() and ID_RE.match(p.name):
                rec = read_json(p / "record.json")
                if rec and (include_inactive or rec.get("status") in ("ready", "pending")):
                    out.append(rec)
        return sorted(out, key=lambda r: r.get("created_at", 0), reverse=True)

    def delete(self, world_id: str) -> dict:
        with self._lock:
            d = self.dir(world_id)
            rec = self.record(world_id)
            if rec.get("status") == "pending":
                raise Conflict(f"world {world_id} is still being built; cancel its job first")
            self.trash.mkdir(parents=True, exist_ok=True)
            dest = self.trash / f"{world_id}__deleted_{time.strftime('%Y%m%d_%H%M%S')}"
            shutil.move(str(d), str(dest))
            return {"id": world_id, "deleted": True, "moved_to": f"trash/{dest.name}"}

    # ---- files -------------------------------------------------------------------------
    def resolve_file(self, world_id: str, rel: str) -> Path:
        """Path of a file inside a world folder. Anything that could leave the folder is refused."""
        base = self.dir(world_id).resolve()
        rel = (rel or "").replace("\\", "/")
        parts = rel.split("/")
        if not rel or rel.startswith("/") or ":" in rel or any(p in ("", ".", "..") or p.startswith(".") for p in parts):
            raise NotFound(rel)
        p = (base / rel).resolve()
        if base not in p.parents or not p.is_file():
            raise NotFound(rel)
        return p

    def files(self, world_id: str) -> list[dict]:
        base = self.dir(world_id)
        out = []
        for name in LISTED_FILES:
            if (base / name).is_file():
                out.append({"path": name, "bytes": (base / name).stat().st_size})
        for d in LISTED_DIRS:
            root = base / d
            if root.is_dir():
                for f in sorted(root.rglob("*")):
                    if f.is_file() and not any(x.startswith(".") for x in f.relative_to(base).parts):
                        out.append({"path": f.relative_to(base).as_posix(), "bytes": f.stat().st_size})
        return out

    def summary(self, world_id: str) -> dict:
        """The record plus what a client needs to show the world: report, exports, viewers, QC."""
        base = self.dir(world_id)
        rec = self.record(world_id)
        rep = read_json(base / "report.json") or {}
        man = read_json(base / "export" / "manifest.json") or {}
        qc = read_json(base / "qc.json") or rep.get("qc")
        gate = (qc or {}).get("gate") if isinstance(qc, dict) else None
        out = dict(rec)
        out["report"] = {k: rep.get(k) for k in ("job_id", "kind", "status", "error", "actual_seconds", "spend_usd")
                         if k in rep}
        if rep.get("estimate"):
            out["report"]["estimated_seconds"] = rep["estimate"].get("total_seconds")
        if rep.get("models_used"):
            out["report"]["models_used"] = [{k: m.get(k) for k in ("name", "source", "license", "commercial")}
                                            for m in rep["models_used"]]
        out["quality_gate"] = gate
        out["stats"] = man.get("stats")
        out["export_files"] = man.get("files", {})
        out["files"] = self.files(world_id)
        viewers = {}
        if (base / "export" / "web" / "index.html").is_file():
            viewers["splats"] = "export/web/index.html"
        if (base / "export" / "viewer.html").is_file():
            viewers["mesh"] = "export/viewer.html"
        out["viewers"] = viewers
        pp = read_json(base / "postprocess.json")
        out["postprocess"] = pp
        if (base / "world.orbisworld").is_file():
            out["bundle"] = "world.orbisworld"
        return out

    # ---- import --------------------------------------------------------------------------
    def import_dir(self, src, title: str | None = None) -> dict:
        """Copy a world from the command line into the library: a saved world folder (with world.json) or a job
        folder (with world/, and optionally export/ and report.json)."""
        src = Path(src).expanduser()
        if src.suffix.lower() == ".orbisworld" and src.is_file():
            return self.import_bundle(src, title)
        if (src / "world" / "world.json").is_file():
            job_dir, world_dir = src, src / "world"
        elif (src / "world.json").is_file():
            job_dir, world_dir = None, src
        else:
            raise Invalid(f"{src} is not a saved world: no world.json in it or in its world/ folder")
        for need in ("gaussians.npz", "mesh.npz"):
            if not (world_dir / need).is_file():
                raise Invalid(f"{world_dir} is incomplete: {need} is missing")
        meta = (read_json(world_dir / "world.json") or {}).get("meta", {})
        rec = self.create("import", title or meta.get("prompt") or src.name,
                          inputs={"source_path": str(src), "mode": meta.get("mode"), "prompt": meta.get("prompt")},
                          status="pending")
        dest = self.dir(rec["id"])
        try:
            shutil.copytree(world_dir, dest / "world")
            if job_dir is not None:
                if (job_dir / "export").is_dir():
                    shutil.copytree(job_dir / "export", dest / "export")
                if (job_dir / "report.json").is_file():
                    shutil.copy2(job_dir / "report.json", dest / "report.json")
        except Exception as ex:
            self.update(rec["id"], status="failed", error=f"import failed: {ex}")
            raise
        return self.update(rec["id"], status="ready")


    def import_bundle(self, path, title: str | None = None) -> dict:
        """Restore a world saved as a ``.orbisworld`` bundle (orbis.bundle): verify every checksum, unpack it into a
        temporary folder, then move world/, export/ and report.json into a new library entry."""
        import zipfile

        from ..bundle import BundleError, unpack_world, verify_bundle
        path = Path(path)
        try:
            info = verify_bundle(path)
        except (BundleError, zipfile.BadZipFile, OSError, KeyError, ValueError) as ex:  # truncated or corrupt
            raise Invalid(f"not a valid .orbisworld bundle: {type(ex).__name__}: {ex}") from None
        rec = self.create("import", title or info.get("prompt") or path.stem,
                          inputs={"bundle": path.name, "bundle_created": info.get("created"),
                                  "orbis_version": info.get("orbis_version")}, status="pending")
        dest = self.dir(rec["id"])
        tmp = dest / ".unpack"
        try:
            unpack_world(path, tmp)
            for name in ("world", "export", "report.json"):
                if (tmp / name).exists():
                    shutil.move(str(tmp / name), str(dest / name))
            shutil.rmtree(tmp, ignore_errors=True)
            if not (dest / "world" / "world.json").is_file():
                raise Invalid("the bundle holds no world/world.json")
        except Exception as ex:
            shutil.rmtree(tmp, ignore_errors=True)
            self.update(rec["id"], status="failed", error=f"bundle import failed: {ex}")
            raise
        return self.update(rec["id"], status="ready")


class UploadStore:
    def __init__(self, home, max_bytes: int = 512 * 1024 * 1024):
        self.root = Path(home) / "uploads"
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_bytes = int(max_bytes)

    def save_stream(self, stream, length: int, filename: str | None) -> dict:
        """Store an upload read from ``stream`` (exactly ``length`` bytes) after checking its type and size."""
        name = safe_filename(filename)
        ext = Path(name).suffix.lower()
        media = "image" if ext in IMAGE_EXT else "video" if ext in VIDEO_EXT else "bundle" if ext in BUNDLE_EXT else None
        if media is None:
            raise Invalid(f"unsupported file type '{ext or name}'. Images: {', '.join(sorted(IMAGE_EXT))}. "
                          f"Videos: {', '.join(sorted(VIDEO_EXT))}. Saved worlds: .orbisworld. Pass the file name as ?filename=...")
        if length <= 0:
            raise Invalid("empty upload: send the file as the request body with a Content-Length")
        if length > self.max_bytes:
            raise TooLarge(f"upload is {length / 1e6:.1f} MB; the limit is {self.max_bytes / 1e6:.0f} MB")
        uid = new_id("u")
        d = self.root / uid
        d.mkdir(parents=True)
        tmp = d / ".part"
        h, n = hashlib.sha256(), 0
        try:
            with open(tmp, "wb") as f:
                while n < length:
                    chunk = stream.read(min(1 << 20, length - n))
                    if not chunk:
                        break
                    f.write(chunk)
                    h.update(chunk)
                    n += len(chunk)
            if n != length:
                raise Invalid(f"upload ended early: received {n} of {length} bytes")
            with open(tmp, "rb") as f:
                head = f.read(16)
            if not _magic_ok(head, ext):
                raise Invalid(f"the file's content is not a {ext} file")
            if media == "image":
                from PIL import Image
                try:
                    with Image.open(tmp) as im:
                        im.verify()
                except Exception as ex:
                    raise Invalid(f"the image cannot be decoded: {ex}") from None
            final = d / name
            os.replace(tmp, final)
        except BaseException:
            shutil.rmtree(d, ignore_errors=True)
            raise
        rec = {"id": uid, "filename": name, "media": media, "bytes": n, "sha256": h.hexdigest(),
               "created_at": time.time()}
        write_json(d / "upload.json", rec)
        return rec

    def get(self, upload_id: str) -> dict:
        rec = read_json(self.root / check_id(upload_id, "u") / "upload.json")
        if rec is None:
            raise NotFound(upload_id)
        return rec

    def path(self, upload_id: str) -> Path:
        rec = self.get(upload_id)
        p = self.root / upload_id / rec["filename"]
        if not p.is_file():
            raise NotFound(upload_id)
        return p


def _magic_ok(head: bytes, ext: str) -> bool:
    if ext == ".png":
        return head.startswith(b"\x89PNG\r\n\x1a\n")
    if ext in (".jpg", ".jpeg"):
        return head.startswith(b"\xff\xd8\xff")
    if ext == ".webp":
        return head[:4] == b"RIFF" and head[8:12] == b"WEBP"
    if ext == ".bmp":
        return head[:2] == b"BM"
    if ext in (".mp4", ".mov", ".m4v"):
        return head[4:8] in (b"ftyp", b"moov", b"mdat", b"wide", b"free", b"skip")
    if ext in (".webm", ".mkv"):
        return head[:4] == b"\x1a\x45\xdf\xa3"
    if ext == ".avi":
        return head[:4] == b"RIFF" and head[8:12] == b"AVI "
    if ext == ".orbisworld":
        return head[:4] == b"PK\x03\x04"  # a zip; orbis.bundle verifies it fully on import
    return False
