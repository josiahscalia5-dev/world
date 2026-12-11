"""Keep static overlays (HUD, letterbox bars) out of the depth model's input. Written by Claude Duet.

`video_to_world` already leaves overlay pixels out of the scene, but the depth model still saw them: a minimap or
a black bar in the input bends the predicted depth of the scene around it (on the synthetic HUD clip the
scale-invariant depth error was about 50 % higher than on the same frames without the HUD). This wraps a
geometry model so it is given the frame with the letterbox bars cropped off and the remaining overlay pixels
inpainted, and the result is pasted back at full size with the cropped and overlay pixels marked invalid."""
from __future__ import annotations

import cv2
import numpy as np


def letterbox_of(mask: np.ndarray, min_share: float = 0.98) -> tuple[int, int, int, int]:
    """Rows/columns at the frame's edges that are (almost) entirely overlay: top, bottom, left, right."""
    H, W = mask.shape
    rows, cols = mask.mean(1) >= min_share, mask.mean(0) >= min_share

    def run(flags) -> int:
        n = 0
        for f in flags:
            if not f:
                break
            n += 1
        return n

    t, b, l, r = run(rows), run(rows[::-1]), run(cols), run(cols[::-1])
    if t + b >= H - 8 or l + r >= W - 8:  # almost the whole frame: nothing sensible to crop to
        return 0, 0, 0, 0
    return t, b, l, r


class OverlayFreeGeometry:
    """A geometry model called on overlay-free input. Same call signature and result type as the model."""

    def __init__(self, geo, overlay: np.ndarray, inpaint_radius: int = 5):
        self.geo, self.overlay = geo, overlay.astype(bool)
        self.box = letterbox_of(self.overlay)
        t, b, l, r = self.box
        H, W = self.overlay.shape
        self.inner = self.overlay[t:H - b, l:W - r]
        self.inpaint_radius = inpaint_radius
        self.calls = 0

    def __getattr__(self, name):  # anything else (repo, device, ...) is the wrapped model's
        return getattr(self.geo, name)

    def _input(self, image: np.ndarray) -> np.ndarray:
        t, b, l, r = self.box
        H, W = image.shape[:2]
        crop = np.ascontiguousarray(image[t:H - b, l:W - r])
        if self.inner.any():
            crop = cv2.inpaint(crop, self.inner.astype(np.uint8) * 255, self.inpaint_radius, cv2.INPAINT_TELEA)
        return crop

    def __call__(self, image: np.ndarray, fov_x: float | None = None, **kw):
        t, b, l, r = self.box
        H, W = image.shape[:2]
        crop = self._input(image)
        fov_c = fov_x
        if fov_x is not None and (l or r):  # same focal length in pixels, narrower image
            f = 0.5 * W / np.tan(np.radians(fov_x) / 2)
            fov_c = float(np.degrees(2 * np.arctan(0.5 * crop.shape[1] / f)))
        res = self.geo(crop, fov_x=fov_c, **kw)
        self.calls += 1
        depth = np.full((H, W), np.inf, np.float32)
        valid = np.zeros((H, W), bool)
        depth[t:H - b, l:W - r] = res.depth
        valid[t:H - b, l:W - r] = res.valid
        valid &= ~self.overlay
        depth[~valid] = np.inf
        res.depth, res.valid = depth, valid
        if getattr(res, "K", None) is not None:
            K = np.array(res.K, np.float64, copy=True)
            K[0, 2] += l
            K[1, 2] += t
            res.K = K
        if getattr(res, "normals", None) is not None:
            n = np.zeros((H, W, 3), np.float32)
            n[t:H - b, l:W - r] = res.normals
            res.normals = n
        return res


def overlay_free(geo, overlay: np.ndarray | None):
    """`geo` itself when there is no overlay, otherwise a wrapper that hides the overlay from it."""
    if geo is None or overlay is None or not overlay.any():
        return geo
    return OverlayFreeGeometry(geo, overlay)
