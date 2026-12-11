"""Visibility-aware multi-view colour for fused splats (Claude Duet, round 5).

Each splat of a video world takes its colour from one frame: the frame that lifted it. That frame's noise, blur,
exposure and the colour of whatever sat in front of the surface at the edges are baked into the splat. Here each
splat instead takes a robust, weighted mean of the colours of every captured frame that sees it unblocked:

1. project the splat centre into each frame; it is *visible* there when the frame's own depth at that pixel agrees
   with the splat's depth within ``tol`` (relative), so frames where something stands in front are left out;
2. sample the frame's colour bilinearly;
3. drop samples further than ``max_dev`` (per channel, 0-1) from the per-splat median (specular highlights,
   moving objects, misregistered frames);
4. weight the rest by 1/z^2 (closer frames see more detail), optionally times a per-frame sharpness weight.

Measured on real footage in round 4 (TUM fr1_xyz, 3 held-out frames, DUET_CHANGES §13): SSIM 0.547 -> 0.567 with
the same PSNR. It is off by default (``Settings.video_colour_blend``) until the round-5 A/B is finished.

numpy only; splats are processed in chunks so memory stays bounded for millions of splats.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np


@dataclass
class BlendFrame:
    """One captured frame: camera (orbis.camera.Camera), image (H,W,3 uint8 or float 0-1), depth (H,W),
    valid (H,W bool) and an optional weight (e.g. sharpness)."""

    camera: object
    image: np.ndarray
    depth: np.ndarray
    valid: np.ndarray
    weight: float = 1.0


def _bilinear(im: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    x0 = np.floor(u).astype(np.int64)
    y0 = np.floor(v).astype(np.int64)
    fx = (u - x0)[:, None]
    fy = (v - y0)[:, None]
    return (im[y0, x0] * (1 - fx) * (1 - fy) + im[y0, x0 + 1] * fx * (1 - fy)
            + im[y0 + 1, x0] * (1 - fx) * fy + im[y0 + 1, x0 + 1] * fx * fy)


def frame_sharpness(image: np.ndarray) -> float:
    """Variance of a 4-neighbour Laplacian of the grey image (higher = sharper). Cheap, numpy only."""
    g = np.asarray(image, np.float32)
    if g.ndim == 3:
        g = g.mean(2)
    if g.max() > 1.5:
        g = g / 255.0
    lap = -4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
    return float(lap.var())


def blend_colours(means: np.ndarray, colors: np.ndarray, frames: list[BlendFrame], tol: float = 0.03,
                  max_dev: float = 0.12, chunk: int = 200_000) -> tuple[np.ndarray, dict]:
    """New (N,3) float32 colours for splats at ``means``. Splats no frame sees keep ``colors``.

    Returns (colours, stats) where stats has ``share_blended`` (splats that got a blended colour),
    ``mean_views`` (frames that saw each blended splat, on average) and ``mean_change`` (mean absolute change of
    the blended colours, 0-1 units).
    """
    means = np.asarray(means, np.float64)
    out = np.asarray(colors, np.float32).copy()
    N = len(means)
    if N == 0 or not frames:
        return out, {"share_blended": 0.0, "mean_views": 0.0, "mean_change": 0.0}
    prepared = []
    for f in frames:
        im = np.asarray(f.image, np.float32)
        if im.max() > 1.5:
            im = im / 255.0
        dref = np.where(f.valid & np.isfinite(f.depth), f.depth, np.inf).astype(np.float64)
        prepared.append((f.camera, im, dref, float(f.weight)))
    n_blend = 0
    views_sum = 0.0
    change_sum = 0.0
    for a in range(0, N, chunk):
        P = means[a:a + chunk]
        n = len(P)
        V = len(prepared)
        S = np.full((n, V, 3), np.nan, np.float32)
        Wt = np.zeros((n, V), np.float32)
        for j, (cam, im, dref, fw) in enumerate(prepared):
            H, W = dref.shape
            uv, z = cam.project(P)
            u, v = uv[:, 0] - 0.5, uv[:, 1] - 0.5  # pixel centres at integer + 0.5
            ins = (z > 0) & (u >= 0) & (v >= 0) & (u < W - 1) & (v < H - 1)
            if not ins.any():
                continue
            idx = np.nonzero(ins)[0]
            d = dref[np.round(v[idx]).astype(np.int64), np.round(u[idx]).astype(np.int64)]
            vis = np.isfinite(d) & (np.abs(z[idx] - d) < tol * d)
            idx = idx[vis]
            if len(idx) == 0:
                continue
            S[idx, j] = _bilinear(im, u[idx], v[idx])
            Wt[idx, j] = fw / np.maximum(z[idx], 1e-3) ** 2
        seen = Wt > 0
        has = seen.any(1)
        if not has.any():
            continue
        Sh, Wh, seenh = S[has], Wt[has], seen[has]
        with warnings.catch_warnings():  # unseen (splat, frame) pairs are all-NaN by design
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(np.where(seenh[..., None], Sh, np.nan), axis=1)
            dev = np.nanmax(np.abs(Sh - med[:, None]), axis=2)
        keep = seenh & (np.nan_to_num(dev, nan=np.inf) < max_dev)
        w = np.where(keep, Wh, 0.0)
        den = w.sum(1)
        num = (np.nan_to_num(Sh) * w[..., None]).sum(1)
        new = np.where(den[:, None] > 0, num / np.maximum(den, 1e-12)[:, None], med).astype(np.float32)
        rows = np.nonzero(has)[0] + a
        change_sum += float(np.abs(new - out[rows]).mean(1).sum())
        out[rows] = np.clip(new, 0.0, 1.0)
        n_blend += len(rows)
        views_sum += float(keep.sum())
    stats = {"share_blended": round(n_blend / N, 4),
             "mean_views": round(views_sum / max(n_blend, 1), 2),
             "mean_change": round(change_sum / max(n_blend, 1), 4)}
    return out, stats
