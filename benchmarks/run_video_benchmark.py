"""Ground-truth benchmark for video-to-world on a procedural room.

Usage:  python -m benchmarks.run_video_benchmark --out results/video_bench.json [--frames 24]

Metrics (after a Sim(3) alignment of estimated to GT camera centres, Umeyama):
  pose_ate_rmse_m, scale_error   - trajectory accuracy and metric-scale error of MoGe+SfM
  depth_absrel, depth_delta1     - per-frame fused depth vs GT depth
  chamfer_acc_m / chamfer_comp_m - reconstruction accuracy / completeness vs GT surface
  fscore@5cm / @10cm             - standard surface reconstruction F-score
  holdout PSNR/SSIM              - novel-view synthesis on withheld frames
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from benchmarks.synthetic import camera_track, make_room, render_sequence
from benchmarks.video_metrics import reconstruction_metrics
from orbis.config import Config
from orbis.orchestrator import Engine
from orbis.pipelines.video import video_to_world
from orbis.qc.metrics import evaluate


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/video_bench.json")
    ap.add_argument("--frames", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--depth-field", action="store_true",
                    help="experimental SfM-anchored depth-correction field (off by default: see STATUS 5c)")
    a = ap.parse_args(argv)
    t0 = time.time()
    mesh = make_room(a.seed)
    cams = camera_track(a.frames)
    frames, gdepths = render_sequence(mesh, cams)
    eng = Engine(Config())
    world = video_to_world("synthetic-room", eng.models, eng.cfg.settings, frames=frames, log=print, stage=eng.stage,
                           depth_field=a.depth_field)
    gen_s = time.time() - t0

    res = {"frames": a.frames, **reconstruction_metrics(world, cams, gdepths),
           "depth_field": world.meta.get("depth_field"),
           "per_frame_scale": [round(float(v.meta.get("align", {}).get("scale", float("nan"))), 4) for v in world.views]}
    qc = evaluate(world)
    res["holdout"] = {k: v for k, v in qc.get("holdout", {}).items() if k.endswith("_mean")}
    res["fidelity_psnr_mean"] = qc["fidelity"]["psnr_mean"]
    res["gaussians"] = len(world.gaussians)
    res["mesh_faces"] = world.mesh.n_faces
    res["seconds_total"] = round(time.time() - t0, 1)
    res["seconds_pipeline"] = round(gen_s, 1)
    res["stages"] = eng._stages
    print(json.dumps(res, indent=1))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    world.save(Path(a.out).with_suffix("") .as_posix() + "_world")


if __name__ == "__main__":
    main()
