"""Grazing surfaces (ground near the horizon) keep their faces; steps between surfaces stay cut."""

import numpy as np

from orbis.camera import Camera
from orbis.export.exporters import scene_scale
from orbis.geometry.backproject import depth_to_mesh
from orbis.world import World


def _ground(H=60, W=40, horizon=10):
    cam = Camera.from_fov(60.0, W, H)
    fy = cam.K[1, 1]
    rows = np.arange(H, dtype=np.float32)[:, None] - horizon + 0.5
    d = np.where(rows > 0, 1.6 * fy / np.maximum(rows, 1e-3), np.inf)  # camera 1.6 above a floor
    return cam, np.repeat(d, W, 1).astype(np.float32)


def test_plane_ratio_keeps_ground_near_horizon():
    cam, d = _ground()
    rgb = np.zeros(d.shape + (3,), np.uint8)
    off = depth_to_mesh(d, rgb, cam)[1]
    on = depth_to_mesh(d, rgb, cam, plane_ratio=1.5)[1]
    assert len(on) > len(off)


def test_plane_ratio_still_cuts_a_step():
    H, W = 30, 30
    cam = Camera.from_fov(60.0, W, H)
    d = np.full((H, W), 2.0, np.float32)
    d[:, 15:] = 6.0
    rgb = np.zeros((H, W, 3), np.uint8)
    V, F, _, pix = depth_to_mesh(d, rgb, cam, plane_ratio=1.5)
    x = (pix % W)[F]
    assert not ((x.min(1) <= 14) & (x.max(1) >= 15)).any()


def test_scene_scale_ignores_sky_cap():
    w = World({})

    class V:  # minimal view stand-in
        depth = np.concatenate([np.full(300, 0.4), np.full(700, 15.0)]).astype(np.float32)

    w.views.append(V())
    assert abs(scene_scale(w) - 0.4) < 1e-6
