"""Real run: image -> world (+expansion), text-prompted edit, camera-path render, export.

Usage: python -m benchmarks.run_image_edit_demo IMAGE --out results/image_demo [--steps 2] [--edit-query chair]
All numbers printed are computed from the produced world.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from orbis.config import Config
from orbis.orchestrator import Engine
from orbis.pipelines.camera_control import render_path
from orbis.pipelines.edit import apply_edit
from orbis.qc.metrics import evaluate
from orbis.world import World


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--prompt", default="")
    ap.add_argument("--edit-query", default="chair")
    ap.add_argument("--edit-op", default="regenerate")
    a = ap.parse_args(argv)
    out = Path(a.out)
    eng = Engine(Config())
    rep = eng.run("image2world", str(out / "gen"), image=a.image, prompt=a.prompt, steps=a.steps)
    w = World.load(out / "gen" / "world")
    res = {"generation": {"gate": rep["qc"]["gate"], "fidelity": rep["qc"]["fidelity"]["psnr_mean"],
                          "coverage": rep["qc"]["coverage"]["coverage_mean"], "seconds": rep["actual_seconds"]}}
    n_before = len(w.gaussians)
    er = apply_edit(w, eng.models, eng.cfg.settings, query=a.edit_query, op=a.edit_op, seed=3)
    res["edit"] = {k: v for k, v in er.items() if k != "selection"}
    res["edit"]["selection"] = {k: v for k, v in er["selection"].items() if k != "per_view"}
    res["edit"]["gaussians_before"] = n_before
    res["edit"]["gaussians_after"] = len(w.gaussians)
    w.save(out / "edited" / "world")
    q = evaluate(w)
    res["after_edit"] = {"fidelity": q["fidelity"]["psnr_mean"], "coverage": q["coverage"]["coverage_mean"],
                         "floater_frac": q["splats"]["floater_frac"]}
    for kind in ("look-around", "dolly"):
        res[f"path_{kind}"] = render_path(w, str(out / f"{kind}.mp4"), kind, frames=48, yaw_span=60, distance=0.8)
    # before/after images of the edit from the view that was regenerated
    from orbis.geometry.raster import render_gaussians
    from PIL import Image
    w0 = World.load(out / "gen" / "world")
    vid = er.get("regenerate", {}).get("from_view", 0)
    cam = w0.view(vid).camera
    a0, _, _ = render_gaussians(w0.gaussians, cam)
    a1, _, _ = render_gaussians(w.gaussians, cam)
    Image.fromarray((np.concatenate([a0, a1], 1).clip(0, 1) * 255).astype(np.uint8)).save(out / "edit_before_after.png")
    (out / "summary.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
