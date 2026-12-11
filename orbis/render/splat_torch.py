"""Pure-PyTorch differentiable Gaussian splat renderer (CPU).

Matches ``orbis.geometry.raster.render_gaussians``: EWA projection with a 0.3 px screen blur, footprint radius
ceil(3 sqrt(lambda_max)), alpha = opacity * exp(power) clamped to 0.99 and skipped below 1/255, front-to-back
compositing over a background colour.

How it stays vectorised without a CUDA tile rasteriser:
1. every visible splat is expanded to the pixels of its (2r+1)^2 footprint, grouped by radius so each group is one
   tensor op ("pairs" = splat x pixel);
2. pairs are sorted by (pixel, splat depth);
3. transmittance is a segmented exclusive cumulative sum of log(1 - alpha) per pixel;
4. colours and alpha are scattered back with ``index_add``.
Memory grows with the number of pairs, so refinement renders at reduced resolution and caps the radius.
"""

from __future__ import annotations

import numpy as np
import torch

ALPHA_MIN = 1.0 / 255.0
ALPHA_MAX = 0.99


def quat_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    """(N,4) w,x,y,z (any norm) -> (N,3,3)."""
    q = q / q.norm(dim=1, keepdim=True).clamp_min(1e-12)
    w, x, y, z = q.unbind(1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], 1).reshape(-1, 3, 3)


def project(means, quats, scales, K, w2c, W, H, near=1e-2, blur=0.3):
    """EWA projection. Returns dict of per-splat screen mean, conic (a,b,c), radius (int, no grad), depth, keep."""
    R_w = w2c[:3, :3]
    pc = means @ R_w.T + w2c[:3, 3]
    z = pc[:, 2]
    keep = z > near
    idx = torch.nonzero(keep).squeeze(1)
    pc, z = pc[idx], z[idx]
    R = quat_to_rotmat(quats[idx])
    M = R * scales[idx][:, None, :]
    cov3 = M @ M.transpose(1, 2)
    covc = R_w @ cov3 @ R_w.T
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    limx = 1.3 * 0.5 * W / fx
    limy = 1.3 * 0.5 * H / fy
    tx = torch.clamp(pc[:, 0] / z, -limx, limx) * z
    ty = torch.clamp(pc[:, 1] / z, -limy, limy) * z
    zero = torch.zeros_like(z)
    J = torch.stack([fx / z, zero, -fx * tx / z ** 2, zero, fy / z, -fy * ty / z ** 2], 1).reshape(-1, 2, 3)
    cov2 = J @ covc @ J.transpose(1, 2)
    a = cov2[:, 0, 0] + blur
    b = cov2[:, 0, 1]
    c = cov2[:, 1, 1] + blur
    det = (a * c - b * b).clamp_min(1e-12)
    with torch.no_grad():
        mid = 0.5 * (a + c)
        lam = mid + torch.sqrt(torch.clamp(mid * mid - det, min=0.1))
        rad = torch.ceil(3.0 * torch.sqrt(lam)).to(torch.int64)
    mx = fx * pc[:, 0] / z + cx
    my = fy * pc[:, 1] / z + cy
    return {"idx": idx, "mx": mx, "my": my, "ca": c / det, "cb": -b / det, "cc": a / det, "rad": rad, "z": z}


def render(means, quats, scales, opacities, colors, K, w2c, W, H, bg=(0.0, 0.0, 0.0), max_radius: int = 16,
           max_radius_frac: float = 0.5):
    """Render (H,W,3) rgb and (H,W) alpha. All inputs are torch tensors (float64 or float32); K (3,3), w2c (4,4).

    Splats with a footprint radius above ``max_radius_frac * max(W,H)`` are skipped like the numba renderer; radii
    above ``max_radius`` are clipped (the footprint is cut, the Gaussian is not) to bound memory.
    """
    dev, dt = means.device, means.dtype
    p = project(means, quats, scales, K, w2c, W, H)
    rad = p["rad"]
    mxd, myd = p["mx"].detach(), p["my"].detach()
    vis = (mxd + rad > 0) & (mxd - rad < W) & (myd + rad > 0) & (myd - rad < H) & (rad < max_radius_frac * max(W, H))
    rad = rad.clamp(max=max_radius)
    sel = torch.nonzero(vis).squeeze(1)
    bgt = torch.as_tensor(bg, dtype=dt, device=dev)
    if len(sel) == 0:
        return bgt.expand(H, W, 3).clone(), torch.zeros(H, W, dtype=dt, device=dev)
    # depth order rank (stable) among the selected splats
    zsel = p["z"][sel].detach()
    rank = torch.empty_like(sel)
    rank[torch.argsort(zsel, stable=True)] = torch.arange(len(sel), device=dev)
    g_list, pix_list, dx_list, dy_list = [], [], [], []
    rs = rad[sel]
    for r in torch.unique(rs).tolist():
        loc = torch.nonzero(rs == r).squeeze(1)  # positions within sel
        o = torch.arange(-r, r + 2, device=dev)  # same pixel span as the numba loop: int(m - r) .. int(m + r) + 1
        oy, ox = torch.meshgrid(o, o, indexing="ij")
        ox, oy = ox.reshape(-1), oy.reshape(-1)
        gx = sel[loc]
        bx = torch.floor(mxd[gx]).to(torch.int64)
        by = torch.floor(myd[gx]).to(torch.int64)
        px = (bx[:, None] + ox[None, :]).reshape(-1)
        py = (by[:, None] + oy[None, :]).reshape(-1)
        gl = loc.repeat_interleave(len(ox))
        ok = (px >= 0) & (px < W) & (py >= 0) & (py < H)
        g_list.append(gl[ok])
        pix_list.append((py * W + px)[ok])
    gl = torch.cat(g_list)
    pix = torch.cat(pix_list)
    gidx = sel[gl]
    px = (pix % W).to(dt) + 0.5
    py = (pix // W).to(dt) + 0.5
    dx = px - p["mx"][gidx]
    dy = py - p["my"][gidx]
    power = -0.5 * (p["ca"][gidx] * dx * dx + 2.0 * p["cb"][gidx] * dx * dy + p["cc"][gidx] * dy * dy)
    oi = p["idx"][gidx]  # index into the original splat arrays
    alpha = opacities[oi] * torch.exp(torch.clamp(power, max=0.0))
    with torch.no_grad():
        use = (power <= 0) & (alpha >= ALPHA_MIN)
    k = torch.nonzero(use).squeeze(1)
    alpha = torch.clamp(alpha[k], max=ALPHA_MAX)
    pix, oi, rk = pix[k], oi[k], rank[gl[k]]
    order = torch.argsort(pix * (len(sel) + 1) + rk)
    alpha, pix, oi = alpha[order], pix[order], oi[order]
    l1m = torch.log1p(-alpha)
    cs = torch.cumsum(l1m, 0)
    excl = cs - l1m
    first = torch.ones_like(pix, dtype=torch.bool)
    first[1:] = pix[1:] != pix[:-1]
    seg = torch.cumsum(first.to(torch.int64), 0) - 1
    start = excl[first]
    T = torch.exp(excl - start[seg])
    w = alpha * T
    n_pix = H * W
    rgb = torch.zeros(n_pix, 3, dtype=dt, device=dev).index_add(0, pix, w[:, None] * colors[oi])
    acc = torch.zeros(n_pix, dtype=dt, device=dev).index_add(0, pix, w)
    rgb = rgb + (1.0 - acc)[:, None] * bgt
    return rgb.reshape(H, W, 3), acc.reshape(H, W)


def render_cloud(g, cam, dtype=torch.float64, **kw):
    """Convenience: render an orbis GaussianCloud with an orbis Camera; returns numpy rgb, alpha."""
    t = lambda a: torch.as_tensor(np.asarray(a), dtype=dtype)
    with torch.no_grad():
        rgb, a = render(t(g.means), t(g.quats), t(g.scales), t(g.opacities), t(g.colors), t(cam.K), t(cam.w2c),
                        cam.width, cam.height, **kw)
    return rgb.numpy().astype(np.float32), a.numpy().astype(np.float32)
