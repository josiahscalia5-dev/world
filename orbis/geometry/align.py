"""Robust depth alignment and seamless residual blending used for spatial consistency."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def fit_scale_shift(pred: np.ndarray, target: np.ndarray, mask: np.ndarray, mode: str = "scale",
                    space: str = "depth", iters: int = 10, max_samples: int = 200_000, seed: int = 0):
    """Fit target ~= s*pred (+t) robustly (IRLS with Huber-like weights).

    space='disparity' fits in inverse depth, which weights near geometry more (good for
    seams close to the camera). Returns dict(scale, shift, inlier_rel_err, n).
    """
    m = mask & np.isfinite(pred) & np.isfinite(target) & (pred > 0) & (target > 0)
    p, t = pred[m].astype(np.float64), target[m].astype(np.float64)
    if len(p) < 16:
        return {"scale": 1.0, "shift": 0.0, "inlier_rel_err": float("nan"), "n": int(len(p)), "ok": False}
    if len(p) > max_samples:
        sel = np.random.default_rng(seed).choice(len(p), max_samples, replace=False)
        p, t = p[sel], t[sel]
    if space == "disparity":
        p, t = 1.0 / p, 1.0 / t
    # robust start (median ratio), then IRLS with Cauchy weights; residual scale from MAD
    s = float(np.median(t / p))
    sh = 0.0
    for _ in range(iters):
        rel = np.abs(s * p + sh - t) / np.maximum(np.abs(t), 1e-9)
        c = 1.4826 * np.median(rel) + 1e-4
        w = 1.0 / (1.0 + (rel / (2.0 * c)) ** 2)
        if mode == "scale":
            s = float(np.sum(w * p * t) / max(np.sum(w * p * p), 1e-12))
        else:
            A = np.stack([p, np.ones_like(p)], 1) * np.sqrt(w)[:, None]
            s, sh = (float(x) for x in np.linalg.lstsq(A, t * np.sqrt(w), rcond=None)[0])
    rel = np.abs(s * p + sh - t) / np.maximum(np.abs(t), 1e-9)
    return {"scale": float(s), "shift": float(sh), "inlier_rel_err": float(np.median(rel)), "n": int(len(p)),
            "space": space, "mode": mode, "ok": True}


def apply_scale_shift(pred: np.ndarray, fit: dict) -> np.ndarray:
    if fit.get("space") == "disparity":
        disp = fit["scale"] / np.maximum(pred, 1e-9) + fit["shift"]
        return np.where(disp > 1e-9, 1.0 / np.maximum(disp, 1e-9), np.inf)
    return pred * fit["scale"] + fit["shift"]


def harmonic_fill(values: np.ndarray, known: np.ndarray, region: np.ndarray) -> np.ndarray:
    """Solve Laplace(x)=0 on ``region`` with Dirichlet boundary from ``known`` pixels.

    Used to propagate the depth residual (rendered - predicted) from the visible part of a
    view smoothly into the inpainted part, so newly generated geometry meets the existing
    geometry without cracks or steps. Pixels in region but with no known neighbours decay
    smoothly. Returns a full array (values outside region are returned unchanged).
    """
    H, W = values.shape
    region = region & ~known
    n = int(region.sum())
    out = values.copy()
    if n == 0:
        return out
    idx = -np.ones((H, W), np.int64)
    idx[region] = np.arange(n)
    ys, xs = np.nonzero(region)
    rows, cols, data = [], [], []
    b = np.zeros(n)
    diag = np.zeros(n)
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        ny, nx = ys + dy, xs + dx
        inside = (ny >= 0) & (ny < H) & (nx >= 0) & (nx < W)
        r = np.nonzero(inside)[0]
        ny, nx = ny[inside], nx[inside]
        diag[r] += 1
        nb_idx = idx[ny, nx]
        unk = nb_idx >= 0
        rows.append(r[unk]); cols.append(nb_idx[unk]); data.append(-np.ones(unk.sum()))
        kn = (~unk) & known[ny, nx]
        np.add.at(b, r[kn], values[ny[kn], nx[kn]])
        # neighbours that are neither unknown-in-region nor known act as zero-flux (Neumann)
        neu = (~unk) & (~known[ny, nx])
        np.subtract.at(diag, r[neu], 1)
    diag = np.maximum(diag, 1e-3)
    A = sp.csr_matrix((np.concatenate(data + [diag]),
                       (np.concatenate(rows + [np.arange(n)]), np.concatenate(cols + [np.arange(n)]))), shape=(n, n))
    A = A + sp.identity(n) * 1e-4  # weak decay towards 0 for disconnected components
    x, info = spla.cg(A, b, rtol=1e-6, maxiter=2000)
    out[region] = x
    return out
