"""Tiny z-buffered point renderer, so inspection works where the numba rasterizer is not installed."""

from __future__ import annotations

import numpy as np


def render_points(verts: np.ndarray, colors: np.ndarray, cam, splat: int = 2, near: float = 1e-3):
    """Renders mesh vertices as small squares. Returns (rgb uint8 HxWx3, depth float32 HxW, coverage bool HxW).

    Meshes back-projected from depth maps carry about one vertex per source pixel, so from a source camera
    this is a faithful stand-in for rasterizing the triangles; ``splat`` closes the gaps between vertices.
    colors: (N,3) float in [0,1] or uint8.
    """
    W, H = int(cam.width), int(cam.height)
    rgb = np.zeros((H, W, 3), np.uint8)
    depth = np.full((H, W), np.inf, np.float32)
    if len(verts) == 0:
        return rgb, depth, np.zeros((H, W), bool)
    uv, z = cam.project(np.asarray(verts, np.float64))
    ok = np.isfinite(z) & (z > near) & np.isfinite(uv).all(1)
    uv, z = uv[ok], z[ok]
    col = np.asarray(colors)[ok]
    col = col if col.dtype == np.uint8 else (np.clip(col, 0, 1) * 255 + 0.5).astype(np.uint8)
    order = np.argsort(-z)                      # far first, so nearer points overwrite them
    uv, z, col = uv[order], z[order], col[order]
    base = np.floor(uv).astype(np.int64)
    for dy in range(splat):
        for dx in range(splat):
            x = base[:, 0] + dx - splat // 2
            y = base[:, 1] + dy - splat // 2
            m = (x >= 0) & (x < W) & (y >= 0) & (y < H)
            xi, yi, zi, ci = x[m], y[m], z[m], col[m]
            idx = yi * W + xi
            # keep, per pixel, the nearest point: last write wins and points are sorted far -> near
            cur = depth.reshape(-1)[idx]
            win = zi <= cur
            depth.reshape(-1)[idx[win]] = zi[win]
            rgb.reshape(-1, 3)[idx[win]] = ci[win]
    return rgb, depth, np.isfinite(depth)
