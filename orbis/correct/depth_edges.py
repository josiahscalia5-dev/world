"""Snap blurry depth edges to the image's colour edges before a view is lifted into 3D.

Monocular depth models (MoGe, Depth Anything, ...) draw object boundaries soft: across a few pixels the depth
slides from the near object to the far wall. Lifted to 3D, those pixels become "flying pixels": a sheet of
stretched triangles and stray splats between foreground and background, which shows up as streaks and ghosts
as soon as the camera moves. The colour image keeps the boundary sharp, so each pixel in the soft band is
reassigned to whichever side (near or far) its colour matches, and takes that side's depth.

Pure numpy + OpenCV, CPU, a few milliseconds at 512 px. Only pixels in the detected band change.
"""

from __future__ import annotations

import cv2
import numpy as np


def edge_band(depth: np.ndarray, valid: np.ndarray, rel_thresh: float = 0.04, radius: int = 3,
              stride: int = 2) -> np.ndarray:
    """Pixels within ``radius`` of a depth discontinuity: a relative depth change > rel_thresh across
    ``stride`` pixels, measured on a median-filtered depth so per-pixel noise does not count as an edge."""
    valid = np.asarray(valid, bool) & np.isfinite(depth) & (depth > 0)
    if not valid.any():
        return np.zeros(depth.shape, bool)
    fill = float(np.median(depth[valid]))
    ld = np.log(np.where(valid, depth, fill)).astype(np.float32)
    ld = cv2.medianBlur(ld, 5)
    lim = float(np.log1p(rel_thresh))
    jump = np.zeros(depth.shape, bool)
    k = int(stride)
    dx = np.abs(ld[:, k:] - ld[:, :-k]) > lim
    dy = np.abs(ld[k:, :] - ld[:-k, :]) > lim
    jump[:, k:] |= dx
    jump[:, :-k] |= dx
    jump[k:, :] |= dy
    jump[:-k, :] |= dy
    if not jump.any():
        return jump & valid
    kk = 2 * radius + 1
    return cv2.dilate(jump.astype(np.uint8), np.ones((kk, kk), np.uint8)).astype(bool) & valid


def snap_depth_edges(image: np.ndarray, depth: np.ndarray, valid: np.ndarray, rel_thresh: float = 0.04,
                     radius: int = 3, min_side_gap: float = 0.05,
                     min_color_sep: float = 0.12) -> tuple[np.ndarray, dict]:
    """Returns (refined depth, info). Pixels in the soft band around depth edges take the near or the far
    side's depth, whichever side's mean colour is closer to theirs. Elsewhere the depth is unchanged.

    image: (H,W,3) uint8 or float; depth: (H,W) float (inf/nan where invalid); valid: (H,W) bool.
    rel_thresh: relative depth change across 2 px that marks an edge; radius: half width of the band and of the window that
    finds the two sides; min_side_gap: near and far must differ by this share of depth, or the pixel is left
    alone (a slanted floor is not an edge); min_color_sep: summed RGB difference (0-3) the two sides need
    before colour may decide.
    """
    H, W = depth.shape
    valid = np.asarray(valid, bool) & np.isfinite(depth) & (depth > 0)
    out = np.where(valid, depth, np.inf).astype(np.float32)
    info = {"band_px": 0, "changed_px": 0, "share_changed": 0.0}
    if not valid.any():
        return out, info
    band = edge_band(out, valid, rel_thresh, radius)
    if not band.any():
        return out, info
    k = 2 * radius + 1
    ker = np.ones((k, k), np.uint8)
    big = float(np.nanmax(out[valid])) * 4 + 1.0
    d_lo = np.where(valid, out, big).astype(np.float32)
    d_hi = np.where(valid, out, 0.0).astype(np.float32)
    near = cv2.erode(d_lo, ker)    # smallest depth in the window
    far = cv2.dilate(d_hi, ker)    # largest depth in the window
    gap = (far - near) / np.maximum(near, 1e-6)

    img = np.asarray(image, np.float32)[..., :3]
    img = img / 255.0 if np.asarray(image).dtype == np.uint8 else img
    # sides are learned only from pixels outside the band (their depth is trustworthy)
    trust = valid & ~band
    mid = 0.5 * (near + far)
    is_near = trust & (out < mid)
    is_far = trust & (out >= mid)
    kw = 6 * radius + 5  # wider than the band, so a band pixel sees trusted pixels on both sides
    k2 = (kw, kw)

    def side_mean(m):
        mf = m.astype(np.float32)
        cnt = cv2.boxFilter(mf, -1, k2, normalize=False)
        col = np.stack([cv2.boxFilter(img[..., c] * mf, -1, k2, normalize=False) for c in range(3)], -1)
        return col / np.maximum(cnt, 1e-6)[..., None], cnt

    def side_depth(m):
        # depth of the nearest trusted pixel on that side (keeps slanted surfaces right, unlike a mean)
        _, lab = cv2.distanceTransformWithLabels((~m).astype(np.uint8), cv2.DIST_L2, 3,
                                                 labelType=cv2.DIST_LABEL_PIXEL)
        ys, xs = np.nonzero(m)
        lut = np.zeros(lab.max() + 1, np.float32)
        lut[lab[ys, xs]] = out[ys, xs]
        return lut[lab]

    c_near, n_near = side_mean(is_near)
    c_far, n_far = side_mean(is_far)
    todo = band & (gap > min_side_gap) & (n_near > 0) & (n_far > 0)
    if not todo.any():
        info["band_px"] = int(band.sum())
        return out, info
    z_near, z_far = side_depth(is_near), side_depth(is_far)
    e_near = np.abs(img - c_near).sum(-1)
    e_far = np.abs(img - c_far).sum(-1)
    take_near = e_near <= e_far
    new = np.where(take_near, z_near, z_far)
    # decide only where the colours say so clearly: the two sides must look different, and the pixel must be
    # clearly closer to one of them (textured or same-coloured sides keep the model's depth)
    sep = np.abs(c_near - c_far).sum(-1)
    todo &= (sep > min_color_sep) & (np.abs(e_near - e_far) > 0.3 * sep)
    out_ref = out.copy()
    out_ref[todo] = new[todo]
    changed = todo & (np.abs(out_ref - out) > 1e-6 * np.maximum(out, 1))
    info.update(band_px=int(band.sum()), changed_px=int(changed.sum()),
                share_changed=round(float(changed.sum()) / float(valid.sum()), 5))
    return out_ref, info
