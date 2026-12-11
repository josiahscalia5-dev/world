"""Experiment: holdout-view picture quality of the fused splats under different colour/density choices."""
import pickle
import sys
import time

sys.path.insert(0, "/home/claude/world")
import numpy as np
from skimage.metrics import structural_similarity

from orbis.camera import Camera
from orbis.geometry.backproject import depth_to_points, discontinuity_mask
from orbis.geometry.gaussians import GaussianCloud, gaussians_from_rgbd
from orbis.geometry.raster import render_gaussians


def score(g, views):
    out = []
    for v in views:
        rgb, d, a = render_gaussians(g, v.camera)
        ref = v.image.astype(np.float32) / 255
        m = a > 0.5
        mse = float(np.mean((rgb - ref) ** 2))
        ssim = structural_similarity(rgb, ref, channel_axis=2, data_range=1.0)
        out.append((10 * np.log10(1 / mse), ssim, m.mean()))
    return np.round(np.mean(out, 0), 3)


def build(cap, stride, dedup_px, sigma=0.6):
    gs, foot = [], []
    for v in cap:
        d = v.depth
        ok = v.valid & np.isfinite(d) & ~discontinuity_mask(np.where(v.valid, d, np.inf), 0.08)
        P = depth_to_points(np.where(ok, d, 1.0), v.camera)
        gs.append(gaussians_from_rgbd(P, v.image, ok, v.camera, view_id=v.id, stride=stride, sigma_scale=sigma))
        foot.append(np.median(d[ok]) / v.camera.K[0, 0])
    g = GaussianCloud.concat(gs)
    vox = float(np.median(foot)) * dedup_px
    key = np.floor(g.means / vox).astype(np.int64)
    _, keep = np.unique(key, axis=0, return_index=True)
    return g.subset(np.sort(keep))


def blend_colours(g, cap, tol=0.03):
    """Visibility-aware colour: each splat takes a robust weighted mean of the colours of every captured frame
    that sees it unblocked (depth test against that frame's depth)."""
    N = len(g)
    S, Wt = [], []
    for v in cap:
        cam = v.camera
        uv, z = cam.project(g.means.astype(np.float64))
        u, w = uv[:, 0] - 0.5, uv[:, 1] - 0.5
        H, W = v.depth.shape
        ins = (z > 0) & (u >= 0) & (w >= 0) & (u < W - 1) & (w < H - 1)
        iu, iv = np.round(u[ins]).astype(int), np.round(w[ins]).astype(int)
        dref = np.where(v.valid, v.depth, np.inf)[iv, iu]
        vis = np.zeros(N, bool)
        vis[ins] = np.abs(z[ins] - dref) < tol * dref
        col = np.full((N, 3), np.nan, np.float32)
        # bilinear colour
        x0, y0 = np.floor(u[vis]).astype(int), np.floor(w[vis]).astype(int)
        fx, fy = (u[vis] - x0)[:, None], (w[vis] - y0)[:, None]
        im = v.image.astype(np.float32) / 255
        col[vis] = (im[y0, x0] * (1 - fx) * (1 - fy) + im[y0, x0 + 1] * fx * (1 - fy)
                    + im[y0 + 1, x0] * (1 - fx) * fy + im[y0 + 1, x0 + 1] * fx * fy)
        wt = np.where(vis, 1.0 / np.maximum(z, 1e-3) ** 2, 0.0)
        S.append(col); Wt.append(wt)
    S = np.stack(S, 1); Wt = np.stack(Wt, 1)  # N x V x 3, N x V
    med = np.nanmedian(np.where(Wt[..., None] > 0, S, np.nan), axis=1)
    near = (Wt > 0) & (np.nanmax(np.abs(S - med[:, None]), axis=2) < 0.12)
    w = np.where(near, Wt, 0)
    num = np.nansum(np.nan_to_num(S) * w[..., None], 1)
    den = w.sum(1)
    out = g.subset(slice(None))
    has = den > 0
    out.colors = np.where(has[:, None], num / np.maximum(den, 1e-12)[:, None], g.colors).astype(np.float32)
    return out, float(has.mean()), float((Wt > 0).sum(1).mean())


if __name__ == "__main__":
    name = sys.argv[1]
    w = pickle.load(open(f"/home/user/diag/world_{name}.pkl", "rb"))["world"]
    hold = [v for v in w.views if v.kind == "holdout"]
    cap = [v for v in w.views if v.kind == "captured"]
    print(name, "holdout", [v.id for v in hold], "captured", len(cap))
    t = time.time(); print("V0 pipeline", len(w.gaussians), score(w.gaussians, hold), round(time.time() - t, 1), flush=True)
    for stride, dd in [(2, 3.0), (1, 1.0), (1, 1.5)]:
        g = build(cap, stride, dd)
        t = time.time(); print(f"rebuild stride {stride} dedup {dd}px", len(g), score(g, hold), round(time.time() - t, 1), flush=True)
        gb, share, nv = blend_colours(g, cap)
        print(f"  + blended colour (share {share:.2f}, {nv:.1f} views/splat)", score(gb, hold), flush=True)
