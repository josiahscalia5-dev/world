"""Reconstruction metrics against ground truth, shared by the video benchmark and the video suite.

After a Sim(3) alignment of estimated to ground-truth camera centres (Umeyama):
  pose_ate_rmse_m, scale_error   trajectory accuracy and metric-scale error
  depth_absrel, depth_delta1     per-frame depth vs ground-truth depth
  chamfer_acc_m / chamfer_comp_m reconstruction accuracy / completeness vs the ground-truth surface
  fscore@5cm / @10cm             standard surface-reconstruction F-score
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from orbis.geometry.backproject import depth_to_points


def umeyama(src: np.ndarray, dst: np.ndarray):
    """Similarity (s, R, t) minimising |s R src + t - dst|^2."""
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


def align_to_gt(world, cams, ids):
    """Sim(3) (s, R, t) taking estimated world coordinates to ground truth, plus both sets of centres."""
    est = [world.view(i).camera for i in ids]
    est_c = np.array([c.center for c in est])
    gt_c = np.array([cams[i].center for i in ids])
    if len(ids) >= 3 and ((est_c - est_c.mean(0)) ** 2).sum() / len(ids) > 1e-12:
        return umeyama(est_c, gt_c), est_c, gt_c
    # Degenerate trajectory (tripod pan, < 3 frames): centres cannot fix a similarity. Align the
    # first camera's orientation and the mean centre; scale stays 1 (unobservable from centres).
    R = cams[ids[0]].c2w[:3, :3] @ est[0].c2w[:3, :3].T
    return (1.0, R, gt_c.mean(0) - R @ est_c.mean(0)), est_c, gt_c


def depth_scale(world, gt_depths: list) -> float | None:
    """Median ratio of true to estimated depth over all views: the world's scale when centres cannot fix it."""
    r = []
    for v in world.views:
        g = gt_depths[v.id]
        m = np.isfinite(g) & v.valid & np.isfinite(v.depth) & (v.depth > 0)
        if m.any():
            r.append(g[m][::5] / v.depth[m][::5])
    return float(np.median(np.concatenate(r))) if r else None


def reconstruction_metrics(world, cams: list, gt_depths: list) -> dict:
    """Metrics of a reconstructed world whose view ids index `cams` / `gt_depths`."""
    ids = [v.id for v in world.views]
    (s, R, t), est_c, gt_c = align_to_gt(world, cams, ids)
    scale_from = "trajectory"
    if s == 1.0 and len(ids) >= 2 and np.allclose(est_c, est_c.mean(0), atol=1e-6):
        # tripod pan: the centres say nothing about scale, so take it from depth (otherwise every depth and
        # surface metric of a rotation-only world measures the depth model's scale, not the reconstruction)
        sd = depth_scale(world, gt_depths)
        if sd:
            mu = est_c.mean(0)
            s, t, scale_from = sd, gt_c.mean(0) - sd * R @ mu, "depth"
    ate = float(np.sqrt(np.mean(np.sum((s * est_c @ R.T + t - gt_c) ** 2, 1))))
    res = {"registered": len(ids), "pose_ate_rmse_m": round(ate, 4), "scale_error": round(abs(1 - s), 4),
           "sim3_scale": round(float(s), 4), "scale_from": scale_from}

    absrel, d1 = [], []
    for v in world.views:
        g = gt_depths[v.id]
        m = np.isfinite(g) & v.valid & np.isfinite(v.depth)
        if not m.any():
            continue
        e = v.depth[m] * s
        absrel.append(np.mean(np.abs(e - g[m]) / g[m]))
        d1.append(np.mean(np.maximum(e / g[m], g[m] / e) < 1.25))
    res["depth_absrel"] = round(float(np.mean(absrel)), 4) if absrel else float("nan")
    res["depth_delta1"] = round(float(np.mean(d1)), 4) if d1 else float("nan")

    fused = [v.id for v in world.views if v.kind != "holdout"]
    gt_pts = np.concatenate([depth_to_points(np.where(np.isfinite(gt_depths[i]), gt_depths[i], 1), cams[i])
                             [np.isfinite(gt_depths[i])][::7] for i in fused])
    rec = world.mesh.verts.astype(np.float64) * s @ R.T + t
    if len(rec) > 400_000:
        rec = rec[np.random.default_rng(0).choice(len(rec), 400_000, replace=False)]
    if len(rec) == 0:
        res.update({"chamfer_acc_m": float("nan"), "chamfer_comp_m": float("nan"), "fscore@5cm": 0.0, "fscore@10cm": 0.0})
        return res
    d_acc, _ = cKDTree(gt_pts).query(rec)
    d_comp, _ = cKDTree(rec).query(gt_pts)
    res["chamfer_acc_m"] = round(float(np.mean(d_acc)), 4)
    res["chamfer_comp_m"] = round(float(np.mean(d_comp)), 4)
    for tau in (0.05, 0.10):
        p, r = np.mean(d_acc < tau), np.mean(d_comp < tau)
        res[f"fscore@{int(tau * 100)}cm"] = round(float(2 * p * r / max(p + r, 1e-9)), 4)
    return res
