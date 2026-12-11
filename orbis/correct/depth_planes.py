"""Flatten the big flat surfaces of a predicted depth map (floor, walls, ceiling, table tops) before lifting.

A monocular depth model bends large planes a little (a low-frequency warp of a few percent) and adds noise, so
a lifted floor is wavy: it reads as bumps, gives a tilted walk surface and smears held-out views. Most of what a
photo shows indoors, and much outdoors, is a handful of planes. This module finds them with RANSAC in camera
space and pulls each pixel that lies near a plane onto it, with a soft weight so there is no step at the edge of a
plane's support. Pixels far from every plane (objects, plants, people) keep their depth.

CPU, numpy + OpenCV, well under a second at 512 px.
"""

from __future__ import annotations

import cv2
import numpy as np


def _rays(K: np.ndarray, H: int, W: int) -> np.ndarray:
    """Per-pixel rays with z = 1 (camera frame), so a point is depth * ray."""
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    x = (u - K[0, 2]) / K[0, 0]
    y = (v - K[1, 2]) / K[1, 1]
    return np.stack([x, y, np.ones_like(x)], -1)


def _plane_depth(n, c, rays):
    den = rays @ n
    with np.errstate(divide="ignore", invalid="ignore"):
        z = c / den
    return np.where((den * c > 0) & np.isfinite(z), z, np.inf)


def find_planes(depth, valid, K, max_planes: int = 6, min_share: float = 0.04, inlier_rel: float = 0.015,
                iters: int = 300, stride: int = 3, seed: int = 0):
    """RANSAC planes ``(n, c)`` with n·X = c in the camera frame, largest first, each with its support share."""
    H, W = depth.shape
    rays = _rays(K, H, W)
    ok = valid & np.isfinite(depth) & (depth > 0)
    sub = np.zeros_like(ok)
    sub[::stride, ::stride] = True
    idx = np.flatnonzero(ok & sub)
    if len(idx) < 50:
        return []
    z = depth.reshape(-1)[idx]
    R = rays.reshape(-1, 3)[idx]
    P = R * z[:, None]
    free = np.ones(len(idx), bool)
    rng = np.random.default_rng(seed)
    planes = []
    n_all = len(idx)
    for _ in range(max_planes):
        cand = np.flatnonzero(free)
        if len(cand) < max(50, min_share * n_all):
            break
        best, best_in = None, None
        for _ in range(iters):
            a, b, c3 = P[rng.choice(cand, 3, replace=False)]
            n = np.cross(b - a, c3 - a)
            nn = np.linalg.norm(n)
            if nn < 1e-9:
                continue
            n = n / nn
            c = float(n @ a)
            zp = _plane_depth(n, c, R[cand])
            inl = np.abs(zp - z[cand]) < inlier_rel * z[cand]
            k = int(inl.sum())
            if best_in is None or k > best_in.sum():
                best, best_in = (n, c), inl
        if best is None or best_in.sum() < min_share * n_all:
            break
        # refine on the inliers (least squares, total) and take them out of the pool
        sel = cand[best_in]
        Q = P[sel]
        mu = Q.mean(0)
        n = np.linalg.svd(Q - mu, full_matrices=False)[2][-1]
        c = float(n @ mu)
        if c < 0:
            n, c = -n, -c
        planes.append({"normal": n, "offset": c, "share": round(len(sel) / n_all, 4)})
        free[sel] = False
    return planes


def flatten_planes(depth, valid, K, inlier_rel: float = 0.03, **kw):
    """Returns (depth with near-plane pixels pulled onto their plane, info)."""
    H, W = depth.shape
    out = np.where(valid, depth, np.inf).astype(np.float32)
    planes = find_planes(out, valid, K, **kw)
    info = {"planes": [{"normal": [round(float(x), 4) for x in p["normal"]], "share": p["share"]} for p in planes],
            "changed_share": 0.0}
    if not planes:
        return out, info
    rays = _rays(K, H, W)
    ok = valid & np.isfinite(out)
    best_r = np.full((H, W), np.inf)
    best_z = out.copy()
    for p in planes:
        zp = _plane_depth(p["normal"], p["offset"], rays)
        r = np.abs(zp - out) / np.maximum(out, 1e-6)
        take = ok & (r < best_r)
        best_r[take], best_z[take] = r[take], zp[take]
    # soft weight: 1 within half of inlier_rel, fading to 0 at inlier_rel, so there is no step where support ends
    w = np.clip((inlier_rel - best_r) / (0.5 * inlier_rel), 0, 1)
    # a plane may only claim pixels that form solid areas, not scattered coplanar specks
    solid = cv2.morphologyEx((w > 0.5).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)).astype(bool)
    w = np.where(cv2.dilate(solid.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool), w, 0.0)
    w = cv2.GaussianBlur(w.astype(np.float32), (0, 0), 1.5) * ok
    res = np.where(ok, (1 - w) * out + w * best_z, out).astype(np.float32)
    info["changed_share"] = round(float((w > 0.05).sum()) / max(int(ok.sum()), 1), 4)
    return res, info
