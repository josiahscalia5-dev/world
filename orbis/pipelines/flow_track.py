"""Depth-assisted fallback tracker for video-to-world (VIDEO_ROADMAP V3: "optical flow + depth PnP").

COLMAP needs distinctive features seen from several angles. Flat-shaded (cel) footage, weak texture and short
segments after a cut often give it too few, and it registers nothing. This tracker needs only two neighbouring
frames at a time: corners are followed with forward-backward Lucas-Kanade flow, lifted to 3D with the first
frame's depth (from the depth model), and the second camera is solved with PnP + RANSAC. Poses are chained from
the first frame of the longest unbroken run (a cut or a lost frame ends a run). The lifted points are returned in
the same shape as `run_sfm`'s sparse tracks, so the rest of the pipeline is unchanged: each frame's depth is
later scaled to agree with them, which removes the depth model's frame-to-frame scale drift.

Written by Claude Duet (video V3). OpenCV only.
"""

from __future__ import annotations

import cv2
import numpy as np


def _grey(img: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img
    return cv2.createCLAHE(2.0, (8, 8)).apply(g)


def track_pair(ga: np.ndarray, gb: np.ndarray, mask: np.ndarray | None = None, max_corners: int = 2000,
               fb_px: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Corner tracks from grey frame a to b that survive a forward-backward check: (pa, pb), pixel centres."""
    m = None if mask is None else np.where(mask, 0, 255).astype(np.uint8)
    p0 = cv2.goodFeaturesToTrack(ga, max_corners, 0.001, 6, mask=m, blockSize=5)
    if p0 is None or len(p0) < 8:
        return np.zeros((0, 2)), np.zeros((0, 2))
    lk = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    p1, st1, _ = cv2.calcOpticalFlowPyrLK(ga, gb, p0, None, **lk)
    p2, st2, _ = cv2.calcOpticalFlowPyrLK(gb, ga, p1, None, **lk)
    ok = (st1.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm((p0 - p2).reshape(-1, 2), axis=1) < fb_px)
    H, W = ga.shape
    pb = p1.reshape(-1, 2)
    ok &= (pb[:, 0] >= 0) & (pb[:, 0] < W) & (pb[:, 1] >= 0) & (pb[:, 1] < H)
    return p0.reshape(-1, 2)[ok].astype(np.float64), pb[ok].astype(np.float64)


def track_with_depth(frames: list[np.ndarray], depth_fn, K: np.ndarray, mask: np.ndarray | None = None,
                     min_inliers: int = 30, max_reproj_px: float = 2.0, log=print) -> dict:
    """Chains camera poses with flow + depth PnP.

    ``depth_fn(i)`` returns (depth (H, W) camera z, valid (H, W) bool) for frame i. Returns {"poses": {i: 4x4
    c2w}, "K", "sparse": {i: (uv, xyz, pid)}, "pts", "cols", "registered", "runs", "inlier_ratio"}. Raises
    RuntimeError when no two neighbouring frames can be linked.
    """
    n = len(frames)
    K = np.asarray(K, np.float64)
    greys = [_grey(f) for f in frames]
    H, W = greys[0].shape
    runs: list[list[int]] = [[0]]
    rel: dict[int, np.ndarray] = {}  # frame b -> 4x4 c2w of b relative to a = b - 1 (camera a frame)
    tracks: dict[int, tuple] = {}
    ratios: dict[int, float] = {}
    gain: dict[int, float] = {0: 1.0}  # depth scale of each frame, chained to the first frame of its run
    for b in range(1, n):
        a = b - 1
        pa, pb = track_pair(greys[a], greys[b], mask)
        T = None
        d, valid = depth_fn(a)
        if a in tracks and a not in gain:
            # the previous link put these points in camera a: scale a's depth to agree with them, so the depth
            # model's frame-to-frame scale drift does not leak into the translation
            pa_prev, pb_prev, Xp = tracks[a]
            Xa_prev = Xp @ rel[a][:3, :3] - rel[a][:3, :3].T @ rel[a][:3, 3]  # camera a-1 -> camera a
            iu = np.clip(pb_prev[:, 0].astype(int), 0, W - 1)
            iv = np.clip(pb_prev[:, 1].astype(int), 0, H - 1)
            da = d[iv, iu]
            okg = valid[iv, iu] & np.isfinite(da) & (da > 0) & (Xa_prev[:, 2] > 0)
            g = float(np.median(Xa_prev[okg, 2] / da[okg])) if okg.sum() >= 10 else 1.0
            gain[a] = g if 0.2 < g < 5 else 1.0
        g_a = gain.setdefault(a, 1.0)
        if len(pa) >= min_inliers:
            iu = np.clip(pa[:, 0].astype(int), 0, W - 1)
            iv = np.clip(pa[:, 1].astype(int), 0, H - 1)
            z = d[iv, iu] * g_a
            ok = valid[iv, iu] & np.isfinite(z) & (z > 0)
            if ok.sum() >= min_inliers:
                rays = np.stack([pa[ok, 0], pa[ok, 1], np.ones(ok.sum())], 1) @ np.linalg.inv(K).T
                Xa = rays * z[ok, None]  # 3D in camera a
                good, rvec, tvec, inl = cv2.solvePnPRansac(Xa, pb[ok], K, None, reprojectionError=max_reproj_px,
                                                           iterationsCount=200, flags=cv2.SOLVEPNP_EPNP)
                if good and inl is not None and len(inl) >= min_inliers:
                    idx = inl.ravel()
                    rvec, tvec = cv2.solvePnPRefineLM(Xa[idx], pb[ok][idx], K, None, rvec, tvec)
                    R, _ = cv2.Rodrigues(rvec)
                    M = np.eye(4)  # camera b from camera a
                    M[:3, :3], M[:3, 3] = R, tvec.ravel()
                    T = np.linalg.inv(M)
                    tracks[b] = (pa[ok][idx], pb[ok][idx], Xa[idx])
                    ratios[b] = round(len(idx) / ok.sum(), 3)
        if T is None:
            runs.append([b])  # a cut or a lost frame: start again
            gain[b] = 1.0
        else:
            rel[b] = T
            runs[-1].append(b)
    best = max(runs, key=len)
    if len(best) < 2:
        raise RuntimeError("depth-assisted tracking failed: no two neighbouring frames could be linked")
    poses = {best[0]: np.eye(4)}
    for b in best[1:]:
        poses[b] = poses[b - 1] @ rel[b]
    # sparse tracks in world coordinates (= first camera of the run), shared by the two frames of each link
    sparse: dict[int, tuple] = {i: (np.zeros((0, 2)), np.zeros((0, 3)), np.zeros(0, np.int64)) for i in range(n)}
    acc: dict[int, list] = {i: [] for i in best}
    pid0, all_pts, all_cols = 0, [], []
    for b in best[1:]:
        pa, pb, Xa = tracks[b]
        Pw = Xa @ poses[b - 1][:3, :3].T + poses[b - 1][:3, 3]
        ids = np.arange(pid0, pid0 + len(Pw))
        pid0 += len(Pw)
        acc[b - 1].append((pa + 0.5, Pw, ids))  # sparse uv use COLMAP's convention (pixel centres at +0.5)
        acc[b].append((pb + 0.5, Pw, ids))
        all_pts.append(Pw)
        c = frames[b - 1][np.clip(pa[:, 1].astype(int), 0, H - 1), np.clip(pa[:, 0].astype(int), 0, W - 1)]
        all_cols.append(c.reshape(-1, 3) / 255.0)
    for i, parts in acc.items():
        if parts:
            sparse[i] = tuple(np.concatenate(p) for p in zip(*parts))
    log(f"[flow-track] placed {len(best)}/{n} frames in the longest run (runs {[len(r) for r in runs]}), "
        f"{pid0} tracked points")
    return {"poses": poses, "K": K, "sparse": sparse, "pts": np.concatenate(all_pts), "cols": np.concatenate(all_cols),
            "registered": best, "runs": [[r[0], r[-1]] for r in runs], "inlier_ratio": ratios}
