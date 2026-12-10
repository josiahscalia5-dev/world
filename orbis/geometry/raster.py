"""CPU renderers written from scratch with numba (no CUDA, no non-commercial code).

* ``render_mesh``      z-buffered triangle rasterizer with perspective-correct colours.
* ``render_gaussians`` EWA 3D-Gaussian splatting (front-to-back alpha compositing,
                       the same image formation model as 3DGS), using band-parallel tiling.

Both return images in [0,1] float32, a depth map (np.inf where empty) and a coverage mask.
They are used for previews, quality evaluation and inpainting masks during world expansion.
"""

from __future__ import annotations

import numba as nb
import numpy as np

from ..camera import Camera, quat_wxyz_to_rotmat

BAND = 16  # rows per parallel band


@nb.njit(cache=True, parallel=True, fastmath=True)
def _raster_tris(px, py, pz, cols, faces, W, H, max_extent):
    rgb = np.zeros((H, W, 3), np.float32)
    zbuf = np.full((H, W), np.inf, np.float32)
    fid = np.full((H, W), -1, np.int32)
    nf = faces.shape[0]
    # per-triangle bounding boxes
    x0 = np.empty(nf, np.int32)
    x1 = np.empty(nf, np.int32)
    y0 = np.empty(nf, np.int32)
    y1 = np.empty(nf, np.int32)
    ok = np.zeros(nf, np.bool_)
    for f in range(nf):
        a, b, c = faces[f, 0], faces[f, 1], faces[f, 2]
        if pz[a] <= 0 or pz[b] <= 0 or pz[c] <= 0:
            continue
        xmin = min(px[a], px[b], px[c])
        xmax = max(px[a], px[b], px[c])
        ymin = min(py[a], py[b], py[c])
        ymax = max(py[a], py[b], py[c])
        if xmax < 0 or ymax < 0 or xmin > W or ymin > H:
            continue
        if xmax - xmin > max_extent or ymax - ymin > max_extent:
            continue
        x0[f] = max(int(np.floor(xmin)), 0)
        x1[f] = min(int(np.ceil(xmax)), W - 1)
        y0[f] = max(int(np.floor(ymin)), 0)
        y1[f] = min(int(np.ceil(ymax)), H - 1)
        ok[f] = True
    nb_bands = (H + 15) // 16
    for band in nb.prange(nb_bands):
        by0 = band * 16
        by1 = min(by0 + 16, H) - 1
        for f in range(nf):
            if not ok[f] or y1[f] < by0 or y0[f] > by1:
                continue
            a, b, c = faces[f, 0], faces[f, 1], faces[f, 2]
            ax, ay, bx, by, cx, cy = px[a], py[a], px[b], py[b], px[c], py[c]
            area = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
            if abs(area) < 1e-12:
                continue
            ia, ib, ic = 1.0 / pz[a], 1.0 / pz[b], 1.0 / pz[c]
            for y in range(max(y0[f], by0), min(y1[f], by1) + 1):
                sy = y + 0.5
                for x in range(x0[f], x1[f] + 1):
                    sx = x + 0.5
                    w0 = ((bx - sx) * (cy - sy) - (cx - sx) * (by - sy)) / area
                    w1 = ((cx - sx) * (ay - sy) - (ax - sx) * (cy - sy)) / area
                    w2 = 1.0 - w0 - w1
                    if w0 < -1e-6 or w1 < -1e-6 or w2 < -1e-6:
                        continue
                    iz = w0 * ia + w1 * ib + w2 * ic
                    z = 1.0 / iz
                    if z < zbuf[y, x]:
                        zbuf[y, x] = z
                        fid[y, x] = f
                        p0 = w0 * ia * z
                        p1 = w1 * ib * z
                        p2 = w2 * ic * z
                        for k in range(3):
                            rgb[y, x, k] = p0 * cols[a, k] + p1 * cols[b, k] + p2 * cols[c, k]
    return rgb, zbuf, fid


def render_mesh(verts: np.ndarray, faces: np.ndarray, colors: np.ndarray, cam: Camera,
                near: float = 1e-3, max_extent_px: float | None = None):
    """Rasterize a vertex-coloured triangle mesh. Returns rgb (H,W,3), depth, mask, face_id."""
    W, H = cam.width, cam.height
    if len(faces) == 0:
        return np.zeros((H, W, 3), np.float32), np.full((H, W), np.inf, np.float32), np.zeros((H, W), bool), np.full((H, W), -1, np.int32)
    pc = cam.world_to_cam(np.asarray(verts, np.float64))
    z = pc[:, 2].copy()
    z[z < near] = -1.0
    zs = np.where(z > 0, z, 1.0)
    px = (cam.K[0, 0] * pc[:, 0] / zs + cam.K[0, 2]).astype(np.float64)
    py = (cam.K[1, 1] * pc[:, 1] / zs + cam.K[1, 2]).astype(np.float64)
    cols = np.asarray(colors, np.float32)
    if cols.max() > 1.5:
        cols = cols / 255.0
    me = float(max_extent_px if max_extent_px is not None else 2 * max(W, H))
    rgb, zbuf, fid = _raster_tris(px, py, z.astype(np.float64), cols, np.ascontiguousarray(faces, np.int64), W, H, me)
    mask = fid >= 0
    return rgb, zbuf, mask, fid


# -------------------------------------------------------------------------------------
# Gaussian splatting
# -------------------------------------------------------------------------------------
@nb.njit(cache=True, parallel=True, fastmath=True)
def _splat(order, mx, my, ca, cb, cc, op, cols, depth, rad, W, H, bg):
    out = np.zeros((H, W, 3), np.float32)
    T = np.ones((H, W), np.float32)
    dacc = np.zeros((H, W), np.float32)
    nb_bands = (H + 15) // 16
    n = order.shape[0]
    for band in nb.prange(nb_bands):
        by0 = band * 16
        by1 = min(by0 + 16, H) - 1
        for oi in range(n):
            g = order[oi]
            r = rad[g]
            if my[g] + r < by0 or my[g] - r > by1:
                continue
            xa = max(int(mx[g] - r), 0)
            xb = min(int(mx[g] + r) + 1, W - 1)
            ya = max(int(my[g] - r), by0)
            yb = min(int(my[g] + r) + 1, by1)
            for y in range(ya, yb + 1):
                dy = y + 0.5 - my[g]
                for x in range(xa, xb + 1):
                    t = T[y, x]
                    if t < 1e-4:
                        continue
                    dx = x + 0.5 - mx[g]
                    power = -0.5 * (ca[g] * dx * dx + 2.0 * cb[g] * dx * dy + cc[g] * dy * dy)
                    if power > 0.0:
                        continue
                    alpha = op[g] * np.exp(power)
                    if alpha < 1.0 / 255.0:
                        continue
                    if alpha > 0.99:
                        alpha = 0.99
                    w = alpha * t
                    out[y, x, 0] += w * cols[g, 0]
                    out[y, x, 1] += w * cols[g, 1]
                    out[y, x, 2] += w * cols[g, 2]
                    dacc[y, x] += w * depth[g]
                    T[y, x] = t * (1.0 - alpha)
    for y in range(H):
        for x in range(W):
            for k in range(3):
                out[y, x, k] += T[y, x] * bg[k]
    return out, T, dacc


def project_gaussians(means, quats_wxyz, scales, cam: Camera, near=1e-2, blur=0.3):
    """EWA projection: returns screen means, inverse 2D covariance (conic), radius, depth."""
    pc = cam.world_to_cam(np.asarray(means, np.float64))
    z = pc[:, 2]
    keep = z > near
    R = quat_wxyz_to_rotmat(quats_wxyz[keep])
    S = np.asarray(scales, np.float64)[keep]
    M = R * S[:, None, :]
    cov3 = M @ np.transpose(M, (0, 2, 1))
    Wr = cam.w2c[:3, :3]
    covc = Wr @ cov3 @ Wr.T
    x, y, zz = pc[keep, 0], pc[keep, 1], z[keep]
    fx, fy = cam.K[0, 0], cam.K[1, 1]
    # clamp like 3DGS to keep the Jacobian sane outside the frustum
    limx = 1.3 * 0.5 * cam.width / fx
    limy = 1.3 * 0.5 * cam.height / fy
    tx = np.clip(x / zz, -limx, limx) * zz
    ty = np.clip(y / zz, -limy, limy) * zz
    J = np.zeros((len(zz), 2, 3))
    J[:, 0, 0] = fx / zz
    J[:, 0, 2] = -fx * tx / zz**2
    J[:, 1, 1] = fy / zz
    J[:, 1, 2] = -fy * ty / zz**2
    cov2 = J @ covc @ np.transpose(J, (0, 2, 1))
    a = cov2[:, 0, 0] + blur
    b = cov2[:, 0, 1]
    c = cov2[:, 1, 1] + blur
    det = a * c - b * b
    det = np.maximum(det, 1e-12)
    mid = 0.5 * (a + c)
    lam = mid + np.sqrt(np.maximum(mid * mid - det, 0.1))
    rad = np.ceil(3.0 * np.sqrt(lam))
    mx = fx * x / zz + cam.K[0, 2]
    my = fy * y / zz + cam.K[1, 2]
    return keep, mx, my, c / det, -b / det, a / det, rad, zz


def render_gaussians(g, cam: Camera, bg=(0.0, 0.0, 0.0), max_radius_frac: float = 0.5):
    """Render a GaussianCloud. Returns rgb (H,W,3), depth (inf where empty), alpha (H,W)."""
    W, H = cam.width, cam.height
    if len(g) == 0:
        return np.tile(np.asarray(bg, np.float32), (H, W, 1)), np.full((H, W), np.inf, np.float32), np.zeros((H, W), np.float32)
    keep, mx, my, ca, cb, cc, rad, z = project_gaussians(g.means, g.quats, g.scales, cam)
    op = g.opacities[keep].astype(np.float64)
    cols = g.colors[keep].astype(np.float64)
    vis = (mx + rad > 0) & (mx - rad < W) & (my + rad > 0) & (my - rad < H) & (rad < max_radius_frac * max(W, H))
    idx = np.nonzero(vis)[0]
    order = idx[np.argsort(z[idx], kind="stable")].astype(np.int64)
    out, T, dacc = _splat(order, mx, my, ca, cb, cc, op, cols, z, rad, W, H, np.asarray(bg, np.float64))
    alpha = 1.0 - T
    with np.errstate(divide="ignore", invalid="ignore"):
        depth = np.where(alpha > 0.5, dacc / np.maximum(alpha, 1e-6), np.inf).astype(np.float32)
    return np.clip(out, 0, 1), depth, alpha
