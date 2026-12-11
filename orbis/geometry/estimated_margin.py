"""Estimated surroundings for a single-photo world (Duet, second account).

A photo shows nothing outside its frame, so a camera that turns or steps sideways in a photo world looks into black.
This adds an *estimated* margin around the frame: the photo's main planes (floor, walls, table tops, found by RANSAC)
are continued outwards, every other surface is continued at the depth of the nearest observed pixel, and colours are
carried outwards from the frame border, more and more smoothed with distance (so the estimate never pretends to show
detail it does not have).

The margin's faces are labelled ``LABEL_LAYER`` (hidden or estimated) and counted in ``world.meta["estimated"]``, so
viewers, QC and the assistant can tell estimated surroundings from what the photo observed. No model, no download;
about a second per photo on CPU.
"""

from __future__ import annotations

import cv2
import numpy as np

from ..camera import Camera
from ..correct.depth_planes import _plane_depth, _rays, find_planes
from ..world import LABEL_LAYER, MeshData
from .backproject import depth_to_mesh, depth_to_points
from .gaussians import GaussianCloud, gaussians_from_rgbd


def estimate_margin(image: np.ndarray, depth: np.ndarray, valid: np.ndarray, K: np.ndarray, frac: float = 0.25,
                    max_planes: int = 6):
    """Returns (K_big, depth_big, rgb_big, est_mask) for a canvas ``frac`` wider on every side."""
    H, W = depth.shape
    m = int(round(frac * max(H, W)))
    Hb, Wb = H + 2 * m, W + 2 * m
    Kb = K.copy().astype(np.float64)
    Kb[0, 2] += m
    Kb[1, 2] += m
    ok = valid & np.isfinite(depth) & (depth > 0)
    planes = find_planes(np.where(ok, depth, np.inf), ok, K, max_planes=max_planes, min_share=0.05, inlier_rel=0.02)
    rays_s = _rays(K, H, W)
    label = np.full((H, W), -1, np.int32)
    best = np.full((H, W), np.inf)
    for k, pl in enumerate(planes):
        n, c = pl["normal"], pl["offset"]
        pd = _plane_depth(n, c, rays_s)
        err = np.abs(pd - depth) / np.maximum(depth, 1e-6)
        take = ok & (err < 0.03) & (err < best)
        label[take] = k
        best[take] = err[take]
    # nearest observed pixel for every canvas pixel
    obs = np.zeros((Hb, Wb), np.uint8)
    obs[m:m + H, m:m + W] = ok
    dist, lab = cv2.distanceTransformWithLabels(1 - obs, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(obs)
    idx_y = np.zeros(lab.max() + 1, np.int32)
    idx_x = np.zeros(lab.max() + 1, np.int32)
    idx_y[lab[ys, xs]] = ys
    idx_x[lab[ys, xs]] = xs
    ny, nx = idx_y[lab] - m, idx_x[lab] - m  # nearest observed pixel in photo coordinates
    big_d = depth[ny, nx].astype(np.float64)
    near_lab = label[ny, nx]
    rays_b = _rays(Kb, Hb, Wb)
    med = float(np.median(depth[ok])) if ok.any() else 1.0
    for k, pl in enumerate(planes):
        sel = near_lab == k
        if sel.any():
            pd = _plane_depth(pl["normal"], pl["offset"], rays_b)
            use = sel & np.isfinite(pd) & (pd > 0.2 * med) & (pd < 4.0 * med)
            big_d[use] = pd[use]
    est = np.ones((Hb, Wb), bool)
    est[m:m + H, m:m + W] = False
    # colours: the photo mirrored outwards (keeps its texture instead of stretching border pixels into streaks),
    # smoothed more and more with distance from the frame so the estimate never pretends to show fine detail
    rgb = cv2.copyMakeBorder(image, m, m, m, m, cv2.BORDER_REFLECT_101).astype(np.float32)
    out = rgb.copy()
    for r, k in ((6, 7), (18, 19), (48, 49)):
        blur = cv2.GaussianBlur(rgb, (k, k), 0)
        w = np.clip((dist - r / 2) / r, 0, 1)[..., None]
        out = out * (1 - w) + blur * w
    # depth: smooth the continued surfaces so the margin does not tear into strips
    sm = cv2.GaussianBlur(big_d.astype(np.float32), (0, 0), 3)
    wd = np.clip(dist / 6.0, 0, 1)
    big_d = (1 - wd) * big_d + wd * sm
    out[m:m + H, m:m + W] = image
    return Kb, big_d.astype(np.float32), np.clip(out + 0.5, 0, 255).astype(np.uint8), est


def add_estimated_margin(world, image, cam, depth, valid, vid: int, frac: float = 0.25, rel_thresh: float = 0.04,
                         gauss_stride: int = 1, gauss_sigma: float = 1.0, stride: int = 2) -> int:
    """Append the estimated margin around one photo to the world's mesh and splats; returns estimated faces."""
    Kb, d, rgb, est = estimate_margin(image, depth, valid, cam.K, frac)
    camb = Camera(Kb, cam.c2w, d.shape[1], d.shape[0])
    mm = (d.shape[0] - depth.shape[0]) // 2
    band = est.copy()
    band[mm - 2:mm + 2, mm:-mm] = True
    band[-mm - 2:-mm + 2, mm:-mm] = True
    band[mm:-mm, mm - 2:mm + 2] = True
    band[mm:-mm, -mm - 2:-mm + 2] = True
    ok = est & np.isfinite(d) & (d > 0)
    face = band & np.isfinite(d) & (d > 0)
    V, F, C, _ = depth_to_mesh(np.where(face, d, 1.0).astype(np.float32), rgb, camb, face,
                               rel_thresh=max(rel_thresh, 0.08), face_mask=face, stride=stride)
    if not len(F):
        return 0
    world.mesh = MeshData.concat([world.mesh, MeshData(V, F, C, np.full(len(F), vid, np.int32),
                                                        np.full(len(F), LABEL_LAYER, np.int16))])
    g = gaussians_from_rgbd(depth_to_points(np.where(ok, d, 1.0), camb), rgb, ok, camb, view_id=vid,
                            stride=max(gauss_stride, stride), sigma_scale=gauss_sigma * stride, label=LABEL_LAYER)
    world.gaussians = GaussianCloud.concat([world.gaussians, g])
    # kept (not saved with the world) so the .glb export can texture the margin from this image at full resolution
    if not hasattr(world, "_estimated_canvas"):
        world._estimated_canvas = {}
    world._estimated_canvas[vid] = (camb, rgb, (cam.width, cam.height))
    e = world.meta.setdefault("estimated", {"margin_faces": 0, "note": "estimated surroundings outside the photo"})
    e["margin_faces"] += int(len(F))
    return int(len(F))
