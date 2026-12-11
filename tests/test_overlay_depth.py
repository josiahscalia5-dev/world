"""Overlay-free depth input (orbis/correct/overlay_depth.py). Written by Claude Duet."""
import numpy as np

from orbis.correct.overlay_depth import OverlayFreeGeometry, letterbox_of, overlay_free
from orbis.models.backends import GeometryResult


class FakeGeo:
    """Records what it was given; depth = 1 + mean brightness, so HUD pixels in the input would show."""

    def __init__(self):
        self.seen = []

    def __call__(self, image, fov_x=None, resolution_level=7):
        self.seen.append((image.copy(), fov_x))
        H, W = image.shape[:2]
        d = np.full((H, W), 1.0 + image.mean() / 255.0, np.float32)
        K = np.array([[100.0, 0, W / 2], [0, 100.0, H / 2], [0, 0, 1]])
        return GeometryResult(d, np.ones((H, W), bool), K, np.zeros((H, W, 3), np.float32), True)


def _hud(H=60, W=80):
    m = np.zeros((H, W), bool)
    m[:6] = m[-6:] = True  # letterbox
    m[20:26, 30:40] = True  # a HUD box
    return m


def test_letterbox_found_and_bounded():
    assert letterbox_of(_hud()) == (6, 6, 0, 0)
    assert letterbox_of(np.ones((60, 80), bool)) == (0, 0, 0, 0)


def test_no_overlay_is_a_no_op():
    g = FakeGeo()
    assert overlay_free(g, None) is g
    assert overlay_free(g, np.zeros((4, 4), bool)) is g


def test_model_sees_cropped_inpainted_frame_and_result_is_full_size():
    H, W = 60, 80
    mask = _hud(H, W)
    img = np.full((H, W, 3), 100, np.uint8)
    img[mask] = 255  # bright HUD and white bars
    g = FakeGeo()
    w = overlay_free(g, mask)
    assert isinstance(w, OverlayFreeGeometry)
    r = w(img, fov_x=60.0)
    seen, fov = g.seen[0]
    assert seen.shape[:2] == (H - 12, W)  # bars cropped
    assert abs(float(seen.mean()) - 100) < 3  # HUD box inpainted from the surroundings
    assert fov == 60.0  # same width: same field of view
    assert r.depth.shape == (H, W) and r.valid.shape == (H, W)
    assert not r.valid[mask].any() and r.valid[~mask].all()
    assert np.isinf(r.depth[mask]).all()
    assert r.K[1, 2] == (H - 12) / 2 + 6


def test_side_bars_narrow_the_field_of_view():
    H, W = 60, 80
    mask = np.zeros((H, W), bool)
    mask[:, :10] = mask[:, -10:] = True
    g = FakeGeo()
    overlay_free(g, mask)(np.zeros((H, W, 3), np.uint8), fov_x=90.0)
    _, fov = g.seen[0]
    f = 0.5 * W / np.tan(np.radians(45))
    assert abs(fov - np.degrees(2 * np.arctan(0.5 * (W - 20) / f))) < 1e-6
