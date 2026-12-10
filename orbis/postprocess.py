"""Post-processing after a world is built: lighting, navigation grid and a single-file bundle.

Written by Claude Duet for its job service (branch ``duet/job-service-lighting``, ``ef22c63``). At integration it
moved here unchanged, except that the bundle now also carries ``report.json`` (model provenance and licenses), so
both job services can use it: ``orbis.jobservice`` (Duet's) and ``orbis.service`` (the engine service).

The layout it expects is the engine's job folder: ``<out>/world/`` (World.save), ``<out>/export/`` and
``<out>/report.json``.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path


def postprocess_job(out: Path) -> dict:
    """After a successful job: lighting (+ lit GLB), the navigation grid, an accuracy inspection and a world bundle.

    Each step is independent and optional: a missing input skips it, an error is recorded, and none of them
    can fail the job, because the world itself is already complete.
    """
    rep: dict = {}
    export, world = out / "export", out / "world"
    try:
        if (export / "panorama.png").is_file():
            from .lighting import add_light_to_glb, estimate_lighting
            from .lighting.estimate import load_panorama
            est = estimate_lighting(load_panorama(export / "panorama.png")).to_dict()
            (export / "lighting.json").write_text(json.dumps(est, indent=1))
            rep["lighting"] = {"key_kind": est["key_kind"], "confidence": est["confidence"], "file": "export/lighting.json"}
            if (export / "world.glb").is_file():
                add_light_to_glb(export / "world.glb", export / "world_lit.glb", est)
                rep["lighting"]["lit_glb"] = "export/world_lit.glb"
        else:
            rep["lighting"] = {"skipped": "no export/panorama.png"}
    except Exception as ex:
        rep["lighting"] = {"error": f"{type(ex).__name__}: {ex}"}
    try:
        if (world / "mesh.npz").is_file():
            from .navigation.navgrid import build_navgrid, load_world_mesh
            g = build_navgrid(*load_world_mesh(world))
            export.mkdir(exist_ok=True)
            g.save(export / "navgrid.json")
            rep["navigation"] = {"file": "export/navgrid.json", **g.stats()}
        else:
            rep["navigation"] = {"skipped": "no world/mesh.npz"}
    except Exception as ex:
        rep["navigation"] = {"error": f"{type(ex).__name__}: {ex}"}
    try:
        # visual accuracy inspection (Claude Duet): report only; corrections stay a separate, explicit step
        if (world / "mesh.npz").is_file():
            from .inspect import inspect_job
            ins = inspect_job(out)
            rep["inspection"] = {"file": "export/inspection.json", "score": ins["score"], "verdict": ins["verdict"],
                                 "issues": len(ins["issues"]), "corrections": ins["corrections"]}
        else:
            rep["inspection"] = {"skipped": "no world/mesh.npz"}
    except Exception as ex:
        rep["inspection"] = {"error": f"{type(ex).__name__}: {ex}"}
    try:
        need = 2 * sum(f.stat().st_size for f in world.rglob("*") if f.is_file()) + 1_000_000_000
        free = shutil.disk_usage(out).free if (world / "world.json").is_file() else 0
        if (world / "world.json").is_file() and free < need:
            rep["bundle"] = {"skipped": f"low disk space: {free / 1e9:.1f} GB free, about {need / 1e9:.1f} GB wanted"}
        elif (world / "world.json").is_file():
            from .bundle import pack_world
            m = pack_world(world, out / "world.orbisworld",
                           report=out / "report.json" if (out / "report.json").is_file() else None)
            rep["bundle"] = {"file": "world.orbisworld", "bytes": (out / "world.orbisworld").stat().st_size,
                             "files": len(m["files"])}
        else:
            rep["bundle"] = {"skipped": "no world/world.json"}
    except Exception as ex:
        rep["bundle"] = {"error": f"{type(ex).__name__}: {ex}"}
    return rep
