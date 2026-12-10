"""Runs every inspection on an engine job folder and writes ``export/inspection.json``."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from .image import compare_views
from .mesh import mesh_findings
from .panorama import panorama_findings
from .render import render_points

SEV = {"high": 3, "medium": 2, "low": 1}


def _renderer():
    try:  # the engine's triangle rasterizer, when numba is installed
        from ..geometry.raster import render_mesh

        def r(m, cam):
            rgb, _, mask, _ = render_mesh(m["verts"], m["faces"], m["colors"], cam)
            rgb = np.asarray(rgb)
            rgb = rgb if rgb.dtype == np.uint8 else (np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)
            return rgb, mask, "triangles"
        return r
    except Exception:
        def r(m, cam):
            rgb, _, cov = render_points(m["verts"], m["colors"], cam)
            return rgb, cov, "points"
        return r


def inspect_job(out, max_views: int = 6, max_render_px: int = 384, write: bool = True) -> dict:
    """Inspects ``<out>/world`` (and ``<out>/export/panorama.png`` when present).

    For up to ``max_views`` source/captured views it renders the mesh from the view's own camera and compares it
    with the view's image (``compare_views``), so the report says where the world fails to reproduce what it was
    built from, and how. Returns {"score", "verdict", "issues", "mesh", "views", "panorama", ...}; ``issues`` is
    sorted worst first and each names a fix (an ``orbis.correct`` step or a pipeline action).
    """
    out = Path(out)
    world = out / "world" if (out / "world" / "world.json").is_file() else out
    t0 = time.time()
    rep: dict = {"format": "orbis-inspection/1", "world": str(world.name), "issues": []}
    m = None
    if (world / "mesh.npz").is_file():
        z = np.load(world / "mesh.npz")
        m = {k: z[k] for k in z.files}
        rep["mesh"] = mesh_findings(m["verts"], m["faces"], m.get("face_label"))
        rep["issues"] += [{"where": "mesh", **i} for i in rep["mesh"]["issues"]]
    views = []
    if m is not None and (world / "world.json").is_file():
        from ..camera import Camera
        meta = json.loads((world / "world.json").read_text())
        render = _renderer()
        picked = [v for v in meta.get("views", []) if v.get("kind") in ("source", "captured")] or meta.get("views", [])
        for vm in picked[:max_views]:
            img_p = world / "views" / f"{vm['id']:03d}.png"
            if not img_p.is_file():
                continue
            src = np.asarray(Image.open(img_p).convert("RGB"))
            cam = Camera.from_dict(vm["camera"])
            s = min(1.0, max_render_px / max(cam.width, cam.height))
            if s < 1.0:
                w2, h2 = max(8, round(cam.width * s)), max(8, round(cam.height * s))
                cam = cam.resized(w2, h2)
                src = np.asarray(Image.fromarray(src).resize((w2, h2), Image.BILINEAR))
            elif src.shape[:2] != (cam.height, cam.width):
                src = np.asarray(Image.fromarray(src).resize((cam.width, cam.height), Image.BILINEAR))
            rgb, cov, how = render(m, cam)
            c = compare_views(src, rgb, coverage=cov, tile=max(8, min(cam.width, cam.height) // 12))
            c.update({"view": vm["id"], "kind": vm.get("kind"), "renderer": how})
            views.append(c)
            worst = max(c["shares"], key=c["shares"].get)
            if c["shares"][worst] > 0.05:
                fix = {"missing": "add or regenerate views covering that area", "mismatch": "re-estimate depth / realign this view",
                       "artifact": "remove_streaks", "blur": "use a higher-resolution source or refine splats",
                       "color": "match exposure and colour across views"}[worst]
                rep["issues"].append({"where": f"view {vm['id']}", "kind": f"view_{worst}",
                                      "severity": "high" if c["shares"][worst] > 0.2 else "medium",
                                      "detail": f"{c['shares'][worst]:.0%} of view {vm['id']} is {worst} when re-rendered (PSNR {c['psnr']})",
                                      "fix": fix})
    rep["views"] = views
    pano = out / "export" / "panorama.png"
    if pano.is_file():
        rep["panorama"] = panorama_findings(np.asarray(Image.open(pano).convert("RGB")))
        rep["issues"] += [{"where": "panorama", **i} for i in rep["panorama"]["issues"]]
    rep["issues"].sort(key=lambda i: -SEV.get(i.get("severity"), 0))
    penalty = sum({"high": 15, "medium": 6, "low": 2}.get(i.get("severity"), 0) for i in rep["issues"])
    fid = [v["score"] for v in views if v.get("score") is not None]
    base = float(np.mean(fid)) if fid else 70.0
    rep["score"] = round(max(0.0, min(100.0, base - penalty + 10)), 1)
    rep["verdict"] = ("good" if rep["score"] >= 75 and not any(i["severity"] == "high" for i in rep["issues"])
                      else "needs fixes" if rep["score"] >= 45 else "poor")
    rep["corrections"] = sorted({i["fix"] for i in rep["issues"] if i["fix"] in
                                 ("remove_floaters", "remove_streaks", "fill_small_holes", "remove_degenerate", "level_floor")})
    rep["seconds"] = round(time.time() - t0, 2)
    if write:
        (out / "export").mkdir(exist_ok=True)
        (out / "export" / "inspection.json").write_text(json.dumps(rep, indent=1))
    return rep
