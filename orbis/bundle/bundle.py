"""``.orbisworld`` bundles.

Layout inside the zip::

    bundle.json          format, Orbis version, creation time, and every file's size and SHA-256
    world/...            the saved world folder (world.json, mesh.npz, gaussians.npz, views/, memory)
    export/...           optional: GLB, PLY, .splat, panorama, viewer, manifest
    report.json          optional: the engine's job report (prompt, QC, models used, licenses)

Unpacking rejects absolute paths, ``..``, links, files outside the manifest, size mismatches and bad checksums,
and refuses bundles that would expand past a size limit, so a bundle from someone else cannot write outside the
target folder or fill the disk.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import stat
import tempfile
import time
import zipfile
import zlib
from pathlib import Path, PurePosixPath

FORMAT = "orbis-world-bundle/1"
MANIFEST = "bundle.json"
_STORE_EXT = {".png", ".jpg", ".jpeg", ".npz", ".glb", ".mp4", ".webp", ".zip"}  # already compressed
_SKIP = {"__pycache__", ".DS_Store"}


class BundleError(ValueError):
    pass


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _files(root: Path):
    for p in sorted(root.rglob("*")):
        if any(part in _SKIP for part in p.parts) or p.is_symlink():
            continue
        if p.is_file():
            yield p


def _orbis_version() -> str:
    try:
        from .. import __version__
        return __version__
    except Exception:  # pragma: no cover
        return "unknown"


def pack_world(world_dir, out_path, export_dir=None, report=None, note: str = "") -> dict:
    """Packs a saved world into ``out_path`` (``.orbisworld``). Returns the manifest.

    ``world_dir`` must hold ``world.json`` (a folder ``World.save`` wrote). ``export_dir`` and ``report`` default
    to the job layout the engine writes (``<job>/world``, ``<job>/export``, ``<job>/report.json``) when present.
    """
    world_dir = Path(world_dir)
    if not (world_dir / "world.json").is_file():
        raise BundleError(f"{world_dir} is not a saved world (no world.json)")
    job = world_dir.parent
    if export_dir is None and (job / "export").is_dir():
        export_dir = job / "export"
    if report is None and (job / "report.json").is_file():
        report = job / "report.json"
    entries: list[tuple[Path, str]] = [(p, "world/" + p.relative_to(world_dir).as_posix()) for p in _files(world_dir)]
    if export_dir:
        export_dir = Path(export_dir)
        entries += [(p, "export/" + p.relative_to(export_dir).as_posix()) for p in _files(export_dir)]
    if report:
        entries.append((Path(report), "report.json"))
    meta = json.loads((world_dir / "world.json").read_text()).get("meta", {})
    manifest = {"format": FORMAT, "orbis_version": _orbis_version(), "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "prompt": meta.get("prompt"), "scene_type": meta.get("scene_type"), "note": note,
                "files": {arc: {"bytes": p.stat().st_size, "sha256": _sha256(p)} for p, arc in entries}}
    manifest["total_bytes"] = sum(f["bytes"] for f in manifest["files"].values())
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".part")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, allowZip64=True) as z:
        z.writestr(MANIFEST, json.dumps(manifest, indent=1))
        for p, arc in entries:
            ctype = zipfile.ZIP_STORED if p.suffix.lower() in _STORE_EXT else zipfile.ZIP_DEFLATED
            z.write(p, arc, compress_type=ctype)
    os.replace(tmp, out_path)  # never leave a half-written bundle under the real name
    return manifest


def _safe_member(name: str) -> bool:
    p = PurePosixPath(name)
    return bool(name) and not p.is_absolute() and ".." not in p.parts and "\\" not in name and ":" not in name


@contextlib.contextmanager
def _open_zip(path):
    """zipfile.ZipFile that reports a truncated, damaged or non-zip file as BundleError (finding 4)."""
    try:
        z = zipfile.ZipFile(path)
    except FileNotFoundError:
        raise
    except (zipfile.BadZipFile, zipfile.LargeZipFile, EOFError, OSError, ValueError) as ex:
        raise BundleError(f"not a readable bundle ({type(ex).__name__}: {ex})") from None
    try:
        with z:
            yield z
    except (zipfile.BadZipFile, EOFError, zlib.error) as ex:
        raise BundleError(f"bundle is damaged ({type(ex).__name__}: {ex})") from None


def _read_manifest(z: zipfile.ZipFile) -> dict:
    try:
        m = json.loads(z.read(MANIFEST))
    except KeyError:
        raise BundleError("not an Orbis world bundle (no bundle.json)") from None
    except ValueError:
        raise BundleError("bundle.json is not valid JSON") from None
    if m.get("format") != FORMAT:
        raise BundleError(f"unsupported bundle format {m.get('format')!r}")
    return m


def verify_bundle(path, max_total_bytes: int = 20 * 1024**3) -> dict:
    """Checks structure, sizes and checksums without extracting. Returns {"ok", "problems", "files", ...}."""
    problems: list[str] = []
    with _open_zip(path) as z:
        m = _read_manifest(z)
        listed = m.get("files", {})
        infos = {i.filename: i for i in z.infolist() if not i.is_dir()}
        total = 0
        for name, info in infos.items():
            if name == MANIFEST:
                continue
            if not _safe_member(name):
                problems.append(f"unsafe path: {name}")
                continue
            if stat.S_ISLNK(info.external_attr >> 16):
                problems.append(f"link not allowed: {name}")
                continue
            if name not in listed:
                problems.append(f"not in manifest: {name}")
                continue
            total += info.file_size
            if info.file_size != listed[name]["bytes"]:
                problems.append(f"size mismatch: {name}")
                continue
            h = hashlib.sha256()
            with z.open(info) as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            if h.hexdigest() != listed[name]["sha256"]:
                problems.append(f"checksum mismatch: {name}")
        for name in listed:
            if name not in infos:
                problems.append(f"missing: {name}")
        if "world/world.json" not in listed:
            problems.append("no world/world.json")
        if total > max_total_bytes:
            problems.append(f"expands to {total} bytes, over the {max_total_bytes} byte limit")
    return {"ok": not problems, "problems": problems, "files": len(listed), "total_bytes": total,
            "prompt": m.get("prompt"), "orbis_version": m.get("orbis_version"), "created": m.get("created")}


def unpack_world(path, out_dir, overwrite: bool = False, max_total_bytes: int = 20 * 1024**3) -> Path:
    """Verifies, then extracts into ``out_dir`` (which then holds world/, export/, report.json).

    Extraction goes to a temporary folder beside ``out_dir`` first and is moved into place only when complete.
    Returns the world folder, ready for ``World.load``.
    """
    v = verify_bundle(path, max_total_bytes)
    if not v["ok"]:
        raise BundleError("bundle failed verification: " + "; ".join(v["problems"][:5]))
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        if not overwrite:
            raise BundleError(f"{out_dir} is not empty (use overwrite=True to replace it)")
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=".unpack-", dir=out_dir.parent))
    try:
        with _open_zip(path) as z:
            for info in z.infolist():
                if info.is_dir() or info.filename == MANIFEST:
                    continue
                dest = tmp / PurePosixPath(info.filename)
                dest.parent.mkdir(parents=True, exist_ok=True)
                with z.open(info) as src, open(dest, "wb") as dst:
                    shutil.copyfileobj(src, dst, 1 << 20)
            (tmp / MANIFEST).write_bytes(z.read(MANIFEST))
        if out_dir.exists():
            shutil.rmtree(out_dir)
        os.replace(tmp, out_dir)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return out_dir / "world"


def bundle_info(path) -> dict:
    with _open_zip(path) as z:
        m = _read_manifest(z)
    groups: dict[str, int] = {}
    for name, f in m["files"].items():
        top = name.split("/", 1)[0] if "/" in name else name
        groups[top] = groups.get(top, 0) + f["bytes"]
    return {k: m.get(k) for k in ("format", "orbis_version", "created", "prompt", "scene_type", "note", "total_bytes")} | {
        "files": len(m["files"]), "bytes_by_part": groups}
