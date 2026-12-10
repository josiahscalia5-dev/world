"""Worker process for one engine-service job.

    python -m orbis.service.worker --job <home>/jobs/<job_id>.json --home <home> [--config cfg.yaml]

It runs the job with the real engine and writes the world and its exports into the world's library folder. It
writes ``<job_id>.result.json`` next to the job record. Progress goes to stdout, which the queue saves as the job
log: the engine's own log lines plus a ``[stage-start] <name>`` line when each stage begins.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from contextlib import contextmanager
from pathlib import Path

from .schemas import DEFAULT_EXPORT_FORMATS
from .store import UploadStore, WorldStore, read_json, write_json


def log(msg: str):
    print(msg, flush=True)


def _engine(config_path: str | None):
    from ..config import Config
    from ..orchestrator import Engine

    class ServiceEngine(Engine):
        @contextmanager
        def stage(self, name: str):
            self.log(f"[stage-start] {name}")
            with super().stage(name):
                yield

    return ServiceEngine(Config.load(config_path), log=log)


def _models_used(eng, world_dir: Path) -> list[dict]:
    """License provenance: the models that made the world, plus any this job used."""
    prior = (read_json(world_dir / "report.json") or {}).get("models_used", [])
    seen = {m.get("name") for m in prior}
    extra = [{"name": c.name, "source": c.source, "license": c.license, "commercial": c.commercial,
              "conditions": c.conditions} for c in eng.models.used_cards.values() if c.name not in seen]
    return [{k: m.get(k) for k in ("name", "source", "license", "commercial", "conditions")} for m in prior] + extra


def _summary(rep: dict) -> dict:
    gate = (rep.get("qc") or {}).get("gate") or {}
    return {"engine_job_id": rep.get("job_id"), "status": rep.get("status"),
            "estimated_seconds": (rep.get("estimate") or {}).get("total_seconds"),
            "actual_seconds": rep.get("actual_seconds"), "quality_gate_pass": gate.get("pass"),
            "export_files": (rep.get("export") or {}).get("files", {}),
            "models_used": [m.get("name") for m in rep.get("models_used", [])]}


def _postprocess(req: dict, wdir: Path) -> dict | None:
    """Lighting (+ lit GLB), navigation grid and a .orbisworld bundle (orbis.postprocess). Never fails the job."""
    if not req.get("postprocess", True):
        return None
    from ..postprocess import postprocess_job
    t0 = time.time()
    log("[stage-start] postprocess")
    pp = postprocess_job(wdir)
    log(f"[stage] postprocess: {time.time() - t0:.1f}s")
    pp["seconds"] = round(time.time() - t0, 1)
    write_json(wdir / "postprocess.json", pp)
    return pp


def run_job(job: dict, store: WorldStore, uploads: UploadStore, config_path: str | None) -> dict:
    result = _run(job, store, uploads, config_path)
    if job["type"] != "evaluate" and job["type"] != "render_path":
        pp = _postprocess(job["request"], store.dir(job["world_id"]))
        if pp is not None:
            result["postprocess"] = pp
    return result


def _run(job: dict, store: WorldStore, uploads: UploadStore, config_path: str | None) -> dict:
    req = job["request"]
    kind = req["type"]
    wdir = store.dir(job["world_id"])
    formats = tuple(req.get("export_formats") or DEFAULT_EXPORT_FORMATS)
    from ..world import World

    if kind in ("text2world", "image2world", "video2world", "expand"):
        eng = _engine(config_path)
        kw = dict(seed=req.get("seed", 0), evaluate=req.get("evaluate", True), export=req.get("export", True),
                  export_formats=formats)
        if kind == "text2world":
            rep = eng.run(kind, str(wdir), prompt=req["prompt"], steps=req.get("steps"),
                          complete=req.get("complete", True), **kw)
        elif kind == "image2world":
            rep = eng.run(kind, str(wdir), image=str(uploads.path(req["upload_id"])), prompt=req.get("prompt", ""),
                          steps=req.get("steps", 0), complete=req.get("complete", True), **kw)
        elif kind == "video2world":
            rep = eng.run(kind, str(wdir), video=str(uploads.path(req["upload_id"])), frames=req["frames"],
                          prep=req.get("prep", True), **kw)
        else:
            world = World.load(store.dir(job["parent_world_id"]) / "world")
            rep = eng.run("expand", str(wdir), world=world, steps=req["steps"], complete=req.get("complete", True), **kw)
        return _summary(rep)

    if kind == "edit":
        from ..export.exporters import export_all
        from ..pipelines.edit import apply_edit
        eng = _engine(config_path)
        parent = store.dir(job["parent_world_id"])
        t0 = time.time()
        with eng.stage("load"):
            world = World.load(parent / "world")
        with eng.stage(f"edit:{req['op']}"):
            rep = apply_edit(world, eng.models, eng.cfg.settings, query=req.get("select"), box=req.get("box"),
                             op=req["op"], translate=req["translate"], rgb=req.get("rgb"), prompt=req.get("prompt", ""),
                             seed=req.get("seed", 0))
        if rep.get("status") != "ok":
            raise RuntimeError(f"the edit changed nothing: {rep.get('status')} (selection: {rep.get('selection')})")
        if req["op"] == "regenerate" and not (rep.get("regenerate") or {}).get("resolved"):
            log("[edit] regenerate: the object was removed, but no inpainting attempt passed the quality gates; "
                "the hole stays open")
        with eng.stage("save"):
            world.save(wdir / "world")
        report = {"job_id": job["id"], "kind": "edit", "status": "ok", "parent_world_id": job["parent_world_id"],
                  "edit": rep}
        if req.get("export", True):
            with eng.stage("export"):
                report["export"] = export_all(world, wdir / "export", formats=formats,
                                              models_used=_models_used(eng, parent))
        report["stages"] = eng._stages
        report["models_used"] = _models_used(eng, parent)
        report["actual_seconds"] = round(time.time() - t0, 1)
        report["spend_usd"] = 0.0
        write_json(wdir / "report.json", report)
        return {"edit": rep, "export_files": (report.get("export") or {}).get("files", {}),
                "actual_seconds": report["actual_seconds"]}

    if kind == "export":
        from ..export.exporters import export_all
        t0 = time.time()
        world = World.load(wdir / "world")
        log("[stage-start] export")
        man = export_all(world, wdir / "export", formats=tuple(req["formats"]),
                         models_used=(read_json(wdir / "report.json") or {}).get("models_used", []))
        log(f"[stage] export: {time.time() - t0:.1f}s")
        return {"export_files": man["files"], "export_report": man["export_report"],
                "actual_seconds": round(time.time() - t0, 1)}

    if kind == "evaluate":
        from ..qc.metrics import evaluate, quality_gate
        eng = _engine(config_path)
        world = World.load(wdir / "world")
        with eng.stage("qc"):
            qc = evaluate(world, eng.models, req.get("prompt") or world.meta.get("prompt", ""))
            qc["gate"] = quality_gate(qc, eng.cfg.gates or None)
        write_json(wdir / "qc.json", qc)
        return {"quality_gate": qc["gate"], "qc_file": "qc.json"}

    if kind == "render_path":
        from ..pipelines.camera_control import render_path
        t0 = time.time()
        world = World.load(wdir / "world")
        out = wdir / "renders" / f"{req['path']}_{job['id'][-6:]}.mp4"
        log("[stage-start] render")
        r = render_path(world, str(out), req["path"], req["frames"], req["fps"], req["yaw_span"], req["distance"])
        log(f"[stage] render: {time.time() - t0:.1f}s")
        r["video"] = out.relative_to(wdir).as_posix()
        r["camera_path"] = out.with_suffix(".json").relative_to(wdir).as_posix()
        return r

    raise ValueError(f"unknown job type {kind!r}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="orbis.service.worker")
    ap.add_argument("--job", required=True)
    ap.add_argument("--home", required=True)
    ap.add_argument("--config", default=None)
    a = ap.parse_args(argv)
    job_path = Path(a.job)
    job = json.loads(job_path.read_text(encoding="utf-8"))
    result_path = job_path.with_name(f"{job['id']}.result.json")
    home = Path(a.home)
    t0 = time.time()
    log(f"[worker] job {job['id']} type={job['type']} world={job.get('world_id')} pid={os.getpid()}")
    try:
        result = run_job(job, WorldStore(home), UploadStore(home), a.config)
    except BaseException as ex:  # noqa: BLE001 - the result file must say what happened, whatever it was
        tb = traceback.format_exc()
        log(tb)
        write_json(result_path, {"status": "error", "error": f"{type(ex).__name__}: {ex}", "traceback": tb,
                                 "seconds": round(time.time() - t0, 1)})
        return 1
    write_json(result_path, {"status": "ok", "result": result, "seconds": round(time.time() - t0, 1)})
    log(f"[worker] done in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
