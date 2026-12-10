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
from scipy.spatial import cKDTree

from benchmarks.synthetic import camera_track, make_room, render_sequence
from orbis.config import Config
from orbis.geometry.backproject import depth_to_points
from orbis.orchestrator import Engine
from orbis.pipelines.video import video_to_world
from orbis.qc.metrics import evaluate


def umeyama(src: np.ndarray, dst: np.ndarray):
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    cov = xd.T @ xs / len(src)
    U, S, Vt = np.linalg.svd(cov)
    D = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[2, 2] = -1
    R = U @ D @ Vt
    var = (xs ** 2).sum() / len(src)
    s = np.trace(np.diag(S) @ D) / var
    t = mu_d - s * R @ mu_s
    return s, R, t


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

    ids = [v.id for v in world.views]
    est_c = np.array([world.view(i).camera.center for i in ids])
    gt_c = np.array([cams[i].center for i in ids])
    s, R, t = umeyama(est_c, gt_c)
    ate = float(np.sqrt(np.mean(np.sum((s * est_c @ R.T + t - gt_c) ** 2, 1))))
    # metric scale error: s == 1 means MoGe recovered true metric scale
    res = {"frames": a.frames, "registered": len(ids), "pose_ate_rmse_m": round(ate, 4),
           "scale_error": round(abs(1 - s), 4), "sim3_scale": round(float(s), 4),
           "depth_field": world.meta.get("depth_field"),
           "per_frame_scale": [round(float(v.meta.get("align", {}).get("scale", float("nan"))), 4) for v in world.views]}

    # depth error per fused frame (in GT units)
    absrel, d1 = [], []
    for v in world.views:
        g = gdepths[v.id]
        m = np.isfinite(g) & v.valid & np.isfinite(v.depth)
        e = v.depth[m] * s
        absrel.append(np.mean(np.abs(e - g[m]) / g[m]))
        d1.append(np.mean(np.maximum(e / g[m], g[m] / e) < 1.25))
    res["depth_absrel"] = round(float(np.mean(absrel)), 4)
    res["depth_delta1"] = round(float(np.mean(d1)), 4)

    # surface accuracy/completeness against the GT surface seen by the fused frames
    fused = [v.id for v in world.views if v.kind != "holdout"]
    gt_pts = np.concatenate([depth_to_points(np.where(np.isfinite(gdepths[i]), gdepths[i], 1), cams[i])[np.isfinite(gdepths[i])][::7] for i in fused])
    rec = world.mesh.verts.astype(np.float64) * s @ R.T + t
    if len(rec) > 400_000:
        rec = rec[np.random.default_rng(0).choice(len(rec), 400_000, replace=False)]
    d_acc, _ = cKDTree(gt_pts).query(rec)
    d_comp, _ = cKDTree(rec).query(gt_pts)
    res["chamfer_acc_m"] = round(float(np.mean(d_acc)), 4)
    res["chamfer_comp_m"] = round(float(np.mean(d_comp)), 4)
    for tau in (0.05, 0.10):
        p, r = np.mean(d_acc < tau), np.mean(d_comp < tau)
        res[f"fscore@{int(tau*100)}cm"] = round(float(2 * p * r / max(p + r, 1e-9)), 4)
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
