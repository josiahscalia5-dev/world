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


def depth_to_mesh(depth: np.ndarray, rgb: np.ndarray, cam: Camera, valid: np.ndarray | None = None,
                  rel_thresh: float = 0.04, stride: int = 1, face_mask: np.ndarray | None = None):
    """Grid-triangulate a depth map, cutting triangles across depth discontinuities.

    face_mask (H,W) optionally restricts which quads are emitted (a quad is emitted if any
    of its corner pixels is in the mask) - used to add only newly revealed regions.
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

    quads = np.ones(a.shape, bool)
    if face_mask is not None:
        fm = face_mask[np.ix_(ys, xs)]
        quads = fm[:-1, :-1] | fm[:-1, 1:] | fm[1:, :-1] | fm[1:, 1:]
    faces = []
    for t in ((a, c, b), (b, c, d)):
        i, j, k = (x[quads].reshape(-1) for x in t)
        g = ok(i, j, k)
        faces.append(np.stack([i[g], j[g], k[g]], 1))
    F = np.concatenate(faces, 0)
    used = np.unique(F)
    remap = np.full(h * w, -1, np.int64)
    remap[used] = np.arange(len(used))
    pix = (ys[:, None] * W + xs[None, :]).reshape(-1)
    return (P.reshape(-1, 3)[used].astype(np.float32), remap[F], C.reshape(-1, 3)[used], pix[used])
