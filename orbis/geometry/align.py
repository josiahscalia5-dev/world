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


def _bilinear(u: np.ndarray, v: np.ndarray, cell: float, gw: int, gh: int):
    """Node indices and weights of the bilinear interpolation of a coarse (gh, gw) node grid."""
    gx, gy = u / cell, v / cell
    x0 = np.clip(np.floor(gx).astype(np.int64), 0, gw - 2)
    y0 = np.clip(np.floor(gy).astype(np.int64), 0, gh - 2)
    fx, fy = gx - x0, gy - y0
    cols = np.stack([y0 * gw + x0, y0 * gw + x0 + 1, (y0 + 1) * gw + x0, (y0 + 1) * gw + x0 + 1], 1)
    vals = np.stack([(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy], 1)
    return cols, vals


def _stencil_rows(idx: list[np.ndarray], coefs: tuple[float, ...], n_nodes: int) -> sp.csr_matrix:
    m = idx[0].size
    cols = np.stack([a.ravel() for a in idx], 1).ravel()
    rows = np.repeat(np.arange(m), len(coefs))
    return sp.csr_matrix((np.tile(np.asarray(coefs, np.float64), m), (rows, cols)), shape=(m, n_nodes))


def smooth_correction_field(shape: tuple[int, int], uv: np.ndarray, log_ratio: np.ndarray, cell: int = 16,
                            smooth: float = 1.0, membrane: float = 0.01, max_abs: float = 0.5, iters: int = 8,
                            min_points: int = 20) -> tuple[np.ndarray, dict]:
    """Smooth log-depth correction anchored at sparse metric points (e.g. SfM tracks).

    Monocular depth carries smooth, low-frequency shape errors (bent planes, compressed far
    range) that a single per-frame scale cannot remove. Given samples r_i = log(z_i / d_i) of
    the true-to-predicted depth ratio at pixels (u_i, v_i), this fits a field f on a coarse node
    grid (spacing ``cell`` px, bilinear inside cells) minimising

        sum_i w_i (f(u_i, v_i) - r_i)^2  +  lam * [bending(f) + membrane * |grad f|^2]

    with thin-plate bending energy (f_xx^2 + 2 f_xy^2 + f_yy^2): linear trends are free and
    point constraints stay well-posed (a hard harmonic/Dirichlet fill at isolated pixels is
    singular in 2-D). IRLS with Cauchy weights rejects mismatched tracks and points on depth
    edges. ``lam = smooth * sum(w) / n_nodes`` keeps the smoothing independent of point
    density. Corrected depth = depth * exp(field). Returns (field HxW float32, info).
    """
    H, W = int(shape[0]), int(shape[1])
    uv = np.asarray(uv, np.float64).reshape(-1, 2)
    r = np.asarray(log_ratio, np.float64).reshape(-1)
    ok = (np.isfinite(r) & np.isfinite(uv).all(1) & (uv[:, 0] >= 0) & (uv[:, 0] <= W - 1)
          & (uv[:, 1] >= 0) & (uv[:, 1] <= H - 1))
    uv, r = uv[ok], r[ok]
    n = int(len(r))
    if n < min_points:
        return np.zeros((H, W), np.float32), {"ok": False, "n": n}
    gw, gh = max(2, int(np.ceil((W - 1) / cell)) + 1), max(2, int(np.ceil((H - 1) / cell)) + 1)
    N = gw * gh
    cols, vals = _bilinear(uv[:, 0], uv[:, 1], cell, gw, gh)
    B = sp.csr_matrix((vals.ravel(), (np.repeat(np.arange(n), 4), cols.ravel())), shape=(n, N))
    node = np.arange(N).reshape(gh, gw)
    regs = []
    if gw >= 3:
        regs.append(_stencil_rows([node[:, :-2], node[:, 1:-1], node[:, 2:]], (1.0, -2.0, 1.0), N))
    if gh >= 3:
        regs.append(_stencil_rows([node[:-2, :], node[1:-1, :], node[2:, :]], (1.0, -2.0, 1.0), N))
    s2, sm = np.sqrt(2.0), np.sqrt(membrane)
    regs.append(_stencil_rows([node[:-1, :-1], node[:-1, 1:], node[1:, :-1], node[1:, 1:]], (s2, -s2, -s2, s2), N))
    regs.append(_stencil_rows([node[:, :-1], node[:, 1:]], (sm, -sm), N))
    regs.append(_stencil_rows([node[:-1, :], node[1:, :]], (sm, -sm), N))
    L = sp.vstack(regs).tocsr()
    LtL = (L.T @ L).tocsc()

    def cauchy(e):
        c = 1.4826 * np.median(np.abs(e)) + 1e-3
        return 1.0 / (1.0 + (e / (2.0 * c)) ** 2)

    w = cauchy(r - np.median(r))  # robust start: residuals about the median ratio
    x = np.zeros(N)
    for _ in range(iters):
        lam = smooth * float(w.sum()) / N
        A = (B.T @ sp.diags(w) @ B).tocsc() + lam * LtL + 1e-8 * sp.identity(N, format="csc")
        x = spla.spsolve(A, B.T @ (w * r))
        e = B @ x - r
        w = cauchy(e)
    yy, xx = np.mgrid[0:H, 0:W]
    fc, fv = _bilinear(xx.ravel().astype(np.float64), yy.ravel().astype(np.float64), cell, gw, gh)
    field = np.clip((fv * x[fc]).sum(1), -max_abs, max_abs).reshape(H, W).astype(np.float32)
    e = B @ np.clip(x, -max_abs, max_abs) - r
    return field, {"ok": True, "n": n, "grid": [gh, gw], "cell": cell,
                   "rms_before": float(np.sqrt(np.mean(r ** 2))), "rms_after": float(np.sqrt(np.mean(e ** 2))),
                   "med_abs_before": float(np.median(np.abs(r))), "med_abs_after": float(np.median(np.abs(e))),
                   "inlier_frac": float(np.mean(w > 0.5)), "field_abs_max": float(np.abs(field).max())}


def harmonic_fill(values: np.ndarray, known: np.ndarray, region: np.ndarray,
                  decay_px: float | None = None) -> np.ndarray:
    """Solve Laplace(x)=0 on ``region`` with Dirichlet boundary from ``known`` pixels.

    Used to propagate the depth residual (rendered - predicted) from the visible part of a
    view smoothly into the inpainted part, so newly generated geometry meets the existing
    geometry without cracks or steps. Pixels in region but with no known neighbours decay
    smoothly. Returns a full array (values outside region are returned unchanged).

    decay_px: solve the screened equation (Laplace - 1/decay_px^2) x = 0 instead, so the
    boundary values fade as exp(-distance / decay_px) into the region. Default: a very weak
    screening (decay ~100 px) that only keeps disconnected components bounded.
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
    screen = 1e-4 if decay_px is None else 1.0 / float(decay_px) ** 2
    A = A + sp.identity(n) * screen  # decay towards 0 (weak by default: bounds disconnected components)
    x, info = spla.cg(A, b, rtol=1e-6, maxiter=2000)
    out[region] = x
    return out
