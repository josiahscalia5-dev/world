"""Camera-tracking (SfM) quality for video worlds: how much of the clip registered, how accurately, and whether
the camera moved enough to measure depth. Works on ``orbis.pipelines.video.run_sfm`` output, numpy only."""

from __future__ import annotations

import numpy as np


def reprojection_errors(poses: dict, K: np.ndarray, sparse: dict) -> dict:
    """Per frame: pixel distance between each observed feature and its 3D point projected through that frame.

    poses: {frame: 4x4 camera-to-world (OpenCV)}; sparse: {frame: (uv (N,2), xyz (N,3), point_id (N,))}.
    Returns {frame: (N,) errors in px}."""
    K = np.asarray(K, np.float64)
    out = {}
    for f, (uv, xyz, _) in sparse.items():
        if f not in poses or not len(uv):
            out[f] = np.zeros(0)
            continue
        w2c = np.linalg.inv(np.asarray(poses[f], np.float64))
        pc = np.asarray(xyz, np.float64) @ w2c[:3, :3].T + w2c[:3, 3]
        z = pc[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            pr = np.stack([K[0, 0] * pc[:, 0] / z + K[0, 2], K[1, 1] * pc[:, 1] / z + K[1, 2]], 1)
        e = np.linalg.norm(pr - np.asarray(uv, np.float64), axis=1)
        out[f] = np.where(z > 0, e, np.inf)
    return out


def triangulation_angles(poses: dict, sparse: dict) -> np.ndarray:
    """Per 3D point, the widest angle (degrees) between the rays of the frames that see it. Small angles mean
    depth along the ray is poorly constrained (the camera mostly turned instead of moving)."""
    rays: dict[int, list] = {}
    for f, (_, xyz, pid) in sparse.items():
        if f not in poses:
            continue
        c = np.asarray(poses[f], np.float64)[:3, 3]
        d = np.asarray(xyz, np.float64) - c
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
        for p, r in zip(np.asarray(pid).tolist(), d):
            rays.setdefault(p, []).append(r)
    ang = []
    for rs in rays.values():
        if len(rs) < 2:
            continue
        R = np.asarray(rs)
        cmin = float(np.clip((R @ R.T).min(), -1, 1))
        ang.append(np.degrees(np.arccos(cmin)))
    return np.asarray(ang)


def _longest_gap(registered: set, n: int) -> int:
    best = run = 0
    for i in range(n):
        run = 0 if i in registered else run + 1
        best = max(best, run)
    return best


def sfm_findings(poses: dict, K, sparse: dict, n_frames: int, image_size: tuple[int, int] | None = None,
                 min_registered: float = 0.5, max_reproj_px: float = 2.0, min_angle_deg: float = 2.0) -> dict:
    """Judges a camera-tracking result. image_size: (W, H), for feature spread. Returns stats and issues; each
    issue names the fix (a capture tip or a pipeline action)."""
    reg = set(poses)
    errs = reprojection_errors(poses, K, sparse)
    all_e = np.concatenate([e[np.isfinite(e)] for e in errs.values()] or [np.zeros(0)])
    per_frame = {int(f): round(float(np.median(e[np.isfinite(e)])), 3) for f, e in errs.items() if np.isfinite(e).any()}
    ang = triangulation_angles(poses, sparse)
    centers = np.array([np.asarray(poses[f])[:3, 3] for f in sorted(reg)]) if reg else np.zeros((0, 3))
    path = float(np.linalg.norm(np.diff(centers, axis=0), axis=1).sum()) if len(centers) > 1 else 0.0
    depths = []
    for f, (_, xyz, _) in sparse.items():
        if f in poses and len(xyz):
            depths.append(np.linalg.norm(np.asarray(xyz) - np.asarray(poses[f])[:3, 3], axis=1))
    med_depth = float(np.median(np.concatenate(depths))) if depths else 0.0
    fwd = np.array([np.asarray(poses[f])[:3, 2] for f in sorted(reg)]) if reg else np.zeros((0, 3))
    yaw = np.degrees(np.unwrap(np.arctan2(fwd[:, 0], fwd[:, 2]))) if len(fwd) else np.zeros(0)
    spread = None
    if image_size and sparse:
        W, H = image_size
        occ = []
        for f, (uv, _, _) in sparse.items():
            if f in poses and len(uv):
                gx = np.clip((np.asarray(uv)[:, 0] / W * 4).astype(int), 0, 3)
                gy = np.clip((np.asarray(uv)[:, 1] / H * 4).astype(int), 0, 3)
                occ.append(len(set(zip(gx.tolist(), gy.tolist()))) / 16)
        spread = round(float(np.median(occ)), 3) if occ else 0.0
    rep = {
        "frames": int(n_frames), "registered": len(reg), "registered_share": round(len(reg) / max(n_frames, 1), 3),
        "longest_unregistered_run": _longest_gap(reg, n_frames),
        "points": int(sum(len(s[0]) for f, s in sparse.items() if f in poses)),
        "reproj_px_median": round(float(np.median(all_e)), 3) if all_e.size else None,
        "reproj_px_p90": round(float(np.percentile(all_e, 90)), 3) if all_e.size else None,
        "reproj_px_per_frame": per_frame,
        "tri_angle_deg_median": round(float(np.median(ang)), 2) if ang.size else None,
        "baseline_to_depth": round(path / med_depth, 3) if med_depth > 0 else None,
        "yaw_span_deg": round(float(yaw.max() - yaw.min()), 1) if yaw.size else 0.0,
        "feature_spread": spread, "issues": [],
    }
    iss = rep["issues"]
    if rep["registered_share"] < min_registered:
        iss.append({"kind": "few_registered", "severity": "high",
                    "detail": f"only {len(reg)} of {n_frames} frames could be placed",
                    "fix": "split the clip at scene cuts and reconstruct each part; drop blurred frames"})
    if rep["longest_unregistered_run"] >= max(3, n_frames // 4):
        iss.append({"kind": "tracking_gap", "severity": "medium",
                    "detail": f"{rep['longest_unregistered_run']} frames in a row were lost (cut, blur or a fast turn)",
                    "fix": "reconstruct the segments on either side separately"})
    if rep["reproj_px_median"] is not None and rep["reproj_px_median"] > max_reproj_px:
        iss.append({"kind": "inaccurate_tracking", "severity": "high" if rep["reproj_px_median"] > 2 * max_reproj_px else "medium",
                    "detail": f"features land {rep['reproj_px_median']:.1f} px from their 3D points (median)",
                    "fix": "filter outlier points (filter_sparse_outliers); check rolling shutter and lens distortion"})
    bad = [f for f, e in per_frame.items() if e > 2 * max_reproj_px]
    if bad:
        iss.append({"kind": "bad_frames", "severity": "low" if len(bad) <= 2 else "medium",
                    "detail": f"{len(bad)} frames track poorly: {sorted(bad)[:8]}", "fix": "drop or down-weight these frames"})
    if rep["tri_angle_deg_median"] is not None and rep["tri_angle_deg_median"] < min_angle_deg:
        iss.append({"kind": "low_parallax", "severity": "medium",
                    "detail": f"the camera mostly turned in place (median ray angle {rep['tri_angle_deg_median']:.1f} deg); "
                              "depth comes from the depth model, not from the video",
                    "fix": "for capture: walk sideways while filming; in the pipeline: trust monocular depth, use SfM for rotation only"})
    if spread is not None and spread < 0.35:
        iss.append({"kind": "clustered_features", "severity": "low",
                    "detail": f"features cover only {spread:.0%} of the frame (low texture)",
                    "fix": "more features (lower detector threshold) or a dense tracker fallback"})
    return rep


def filter_sparse_outliers(poses: dict, K, sparse: dict, max_px: float = 4.0) -> tuple[dict, dict]:
    """Drops sparse points whose reprojection error exceeds ``max_px`` before they are used to correct depth.

    Returns (filtered sparse, {"removed": n, "kept": n})."""
    errs = reprojection_errors(poses, K, sparse)
    out, removed, kept = {}, 0, 0
    for f, (uv, xyz, pid) in sparse.items():
        e = errs.get(f, np.zeros(0))
        keep = np.isfinite(e) & (e <= max_px) if len(e) == len(uv) else np.ones(len(uv), bool)
        out[f] = (np.asarray(uv)[keep], np.asarray(xyz)[keep], np.asarray(pid)[keep])
        removed += int((~keep).sum())
        kept += int(keep.sum())
    return out, {"removed": removed, "kept": kept}
