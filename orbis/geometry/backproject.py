"""Depth maps -> points and discontinuity-aware triangle meshes."""

from __future__ import annotations

import numpy as np

from ..camera import Camera


def depth_to_points(depth: np.ndarray, cam: Camera) -> np.ndarray:
    """Camera z-depth (H,W) -> world points (H,W,3)."""
    H, W = depth.shape
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    x = (u - cam.K[0, 2]) / cam.K[0, 0] * depth
    y = (v - cam.K[1, 2]) / cam.K[1, 1] * depth
    pc = np.stack([x, y, depth], -1)
    return pc @ cam.c2w[:3, :3].T + cam.c2w[:3, 3]


# Minimum share of a steep view's new geometry that must face the expected way (orientation gate
# and QC). Calibrated on the session-3 pre-patch world: see tests/test_orientation_gate.py.
ORIENT_MIN = {"floor": 0.40, "ceiling": 0.25, "pole": 0.50, "ground": 0.25}


def surface_normals(depth: np.ndarray, valid: np.ndarray, cam: Camera) -> np.ndarray:
    """World-space unit normals (H,W,3) from central differences of the back-projected depth,
    oriented towards the camera; NaN where a pixel or one of its 4 neighbours is invalid."""
    H, W = depth.shape
    P = depth_to_points(np.where(valid, depth, np.nan).astype(np.float64), cam)
    n = np.full((H, W, 3), np.nan)
    if H < 3 or W < 3:
        return n
    c = np.cross(P[1:-1, 2:] - P[1:-1, :-2], P[2:, 1:-1] - P[:-2, 1:-1])
    c /= np.linalg.norm(c, axis=-1, keepdims=True) + 1e-12
    flip = (c * (cam.center - P[1:-1, 1:-1])).sum(-1) < 0
    c[flip] *= -1
    n[1:-1, 1:-1] = c
    return n


def orientation_fractions(normals: np.ndarray, region: np.ndarray, expected: np.ndarray, cos_min: float = 0.8) -> dict:
    """Share of the region's valid normals within ~37 deg of `expected` (e.g. world up for a
    floor) and of its opposite, and the region's share of valid normals."""
    d = normals[region] @ np.asarray(expected, np.float64)
    ok = np.isfinite(d)
    if not ok.any():
        return {"up": 0.0, "down": 0.0, "valid": 0.0}
    return {"up": float(np.mean(d[ok] > cos_min)), "down": float(np.mean(d[ok] < -cos_min)),
            "valid": float(ok.mean())}


def discontinuity_mask(depth: np.ndarray, rel_thresh: float = 0.04) -> np.ndarray:
    """True at pixels that sit on a depth edge (relative jump to any 4-neighbour)."""
    d = np.where(np.isfinite(depth), depth, np.nan)
    m = np.zeros(d.shape, bool)
    for sl_a, sl_b in (((slice(None), slice(1, None)), (slice(None), slice(None, -1))),
                       ((slice(1, None), slice(None)), (slice(None, -1), slice(None)))):
        a, b = d[sl_a], d[sl_b]
        with np.errstate(invalid="ignore"):
            r = np.abs(a - b) / np.minimum(a, b)
        e = ~(r <= rel_thresh)
        m[sl_a] |= e
        m[sl_b] |= e
    return m


_NB8 = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))


def _shift(a: np.ndarray, dy: int, dx: int, fill=0):
    """out[y, x] = a[y + dy, x + dx] (zero/fill outside)."""
    out = np.full_like(a, fill)
    H, W = a.shape[:2]
    ys, yd = (slice(0, H - dy), slice(dy, H)) if dy >= 0 else (slice(-dy, H), slice(0, H + dy))
    xs, xd = (slice(0, W - dx), slice(dx, W)) if dx >= 0 else (slice(-dx, W), slice(0, W + dx))
    out[ys, xs] = a[yd, xd]
    return out


def background_layer(depth: np.ndarray, rgb: np.ndarray, valid: np.ndarray, rel_thresh: float = 0.04,
                     width: int = 24) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Layered-depth extension: continue the *background* surface behind occluding edges.

    A single RGB-D view has no information behind foreground silhouettes, so moving the
    camera opens black cracks there. Like the layered-depth step of 3D-photo methods, we
    propagate background depth/colour from the far side of every depth edge up to `width`
    pixels underneath the foreground (only into pixels that are clearly nearer, so the layer
    always lies behind what the source view sees). Returns (mask, depth, rgb) of the hidden
    layer; the caller turns it into extra mesh faces and Gaussians.
    """
    H, W = depth.shape
    d = np.where(valid & np.isfinite(depth), depth, 0.0).astype(np.float32)
    col = rgb.astype(np.float32)
    lay_m = np.zeros((H, W), bool)
    lay_d = np.zeros((H, W), np.float32)
    lay_c = np.zeros((H, W, 3), np.float32)
    src_d, src_c = d, col  # first sources: every visible pixel
    thr = 1.0 + 2.0 * rel_thresh
    eligible = d > 0
    for _ in range(width):
        best = np.zeros((H, W), np.float32)
        best_c = np.zeros((H, W, 3), np.float32)
        for dy, dx in _NB8:
            nd = _shift(src_d, dy, dx)
            take = eligible & ~lay_m & (nd > d * thr) & (nd > best)
            if take.any():
                best[take] = nd[take]
                best_c[take] = _shift(src_c, dy, dx)[take]
        new = best > 0
        if not new.any():
            break
        lay_m |= new
        lay_d[new] = best[new]
        lay_c[new] = best_c[new]
        src_d = np.where(new, best, 0.0).astype(np.float32)
        src_c = best_c
    if lay_m.any():
        # soften copy streaks: normalised blur of colour and depth inside the layer
        import cv2
        w = cv2.GaussianBlur(lay_m.astype(np.float32), (7, 7), 0)
        ok = w > 1e-3
        for k in range(3):
            lay_c[..., k] = np.where(ok, cv2.GaussianBlur(lay_c[..., k] * lay_m, (7, 7), 0) / np.maximum(w, 1e-3), 0)
        ld = np.where(ok, cv2.GaussianBlur(lay_d * lay_m, (5, 5), 0) /
                      np.maximum(cv2.GaussianBlur(lay_m.astype(np.float32), (5, 5), 0), 1e-3), 0)
        lay_d = np.where(lay_m, np.maximum(ld, d * thr), 0).astype(np.float32)
    return lay_m, lay_d, np.clip(lay_c, 0, 255)


def depth_to_mesh(depth: np.ndarray, rgb: np.ndarray, cam: Camera, valid: np.ndarray | None = None,
                  rel_thresh: float = 0.04, stride: int = 1, face_mask: np.ndarray | None = None,
                  plane_ratio: float = 0.0):
    """Grid-triangulate a depth map, cutting triangles across depth discontinuities.

    face_mask (H,W) optionally restricts which quads are emitted (a quad is emitted if any
    of its corner pixels is in the mask) - used to add only newly revealed regions.
    plane_ratio > 1 keeps a face that the ratio test cuts when its depth ratio stays under
    plane_ratio and the disparity changes linearly through it in x and y (a surface seen at a
    grazing angle, like ground near the horizon, not a step between two surfaces).
    Returns verts (N,3) world, faces (M,3) int64, colors (N,3) float32 in [0,1], pix (N,) idx.
    """
    H, W = depth.shape
    ys, xs = np.arange(0, H, stride), np.arange(0, W, stride)
    D = depth[np.ix_(ys, xs)]
    P = depth_to_points(depth, cam)[np.ix_(ys, xs)]
    C = rgb[np.ix_(ys, xs)].astype(np.float32)
    if C.max() > 1.5:
        C /= 255.0
    V = np.isfinite(D) & (D > 0)
    if valid is not None:
        V &= valid[np.ix_(ys, xs)]
    h, w = D.shape
    idx = np.arange(h * w).reshape(h, w)
    a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:]
    Df = D.reshape(-1)
    Vf = V.reshape(-1)

    def ok(i, j, k):
        good = Vf[i] & Vf[j] & Vf[k]
        z = np.stack([Df[i], Df[j], Df[k]], 0)
        with np.errstate(invalid="ignore"):
            good &= (z.max(0) / z.min(0)) <= (1 + rel_thresh * stride)
        return good

    plane_x = plane_y = None
    if plane_ratio > 1:
        with np.errstate(divide="ignore", invalid="ignore"):
            q = np.where(V, 1.0 / D, np.nan)

        def lin(g):  # g[..., k] = step k; ok where the steps before and after match it
            out = np.zeros(g.shape, bool)
            mid, lo, hi = g[..., 1:-1], g[..., :-2], g[..., 2:]
            tol = 0.3 * np.abs(mid) + 1e-9
            with np.errstate(invalid="ignore"):
                out[..., 1:-1] = (np.abs(lo - mid) <= tol) & (np.abs(hi - mid) <= tol)
            return out

        plane_x = lin(np.diff(q, axis=1))          # (h, w-1): pair (x, x+1)
        plane_y = lin(np.diff(q, axis=0).T).T      # (h-1, w): pair (y, y+1)
    quads = np.ones(a.shape, bool)
    if face_mask is not None:
        fm = face_mask[np.ix_(ys, xs)]
        quads = fm[:-1, :-1] | fm[:-1, 1:] | fm[1:, :-1] | fm[1:, 1:]
    faces = []
    for n, t in enumerate(((a, c, b), (b, c, d))):
        i, j, k = (x[quads].reshape(-1) for x in t)
        g = ok(i, j, k)
        if plane_x is not None:
            px = (plane_x[:-1, :] if n == 0 else plane_x[1:, :])[quads]
            py = (plane_y[:, :-1] if n == 0 else plane_y[:, 1:])[quads]
            z = np.stack([Df[i], Df[j], Df[k]], 0)
            with np.errstate(invalid="ignore"):
                g |= Vf[i] & Vf[j] & Vf[k] & px & py & ((z.max(0) / z.min(0)) <= plane_ratio)
        faces.append(np.stack([i[g], j[g], k[g]], 1))
    F = np.concatenate(faces, 0)
    used = np.unique(F)
    remap = np.full(h * w, -1, np.int64)
    remap[used] = np.arange(len(used))
    pix = (ys[:, None] * W + xs[None, :]).reshape(-1)
    return (P.reshape(-1, 3)[used].astype(np.float32), remap[F], C.reshape(-1, 3)[used], pix[used])
