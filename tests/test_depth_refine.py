"""Depth corrections applied to a source photo before it is lifted (orbis/correct/depth_edges.py, depth_planes.py)."""

import cv2
import numpy as np

from orbis.camera import Camera
from orbis.correct.depth_edges import edge_band, snap_depth_edges
from orbis.correct.depth_planes import find_planes, flatten_planes


def _square_scene(blur=1.5, noise=0.0, seed=0):
    H, W = 64, 80
    d = np.full((H, W), 4.0, np.float32)
    d[16:48, 20:60] = 2.0
    img = np.zeros((H, W, 3), np.uint8)
    img[...] = (40, 60, 200)
    img[16:48, 20:60] = (220, 180, 40)
    inv = cv2.GaussianBlur(1.0 / d, (0, 0), blur) if blur else 1.0 / d
    soft = (1.0 / inv).astype(np.float32)
    if noise:
        soft *= 1 + noise * np.random.default_rng(seed).normal(0, 1, soft.shape).astype(np.float32)
    return img, d, soft, np.ones((H, W), bool)


def test_edge_band_ignores_noise_but_finds_edges():
    _, d, soft, valid = _square_scene(blur=0, noise=0.01)
    band = edge_band(soft, valid, 0.04, 2)
    assert band[16, 30] and band[30, 20]          # on the square's edges
    assert not band[2, 2] and not band[32, 40]    # flat noisy wall and square middle stay out
    assert band.mean() < 0.3


def test_snap_removes_flying_pixels_at_a_soft_edge():
    img, d, soft, valid = _square_scene(blur=1.5)
    out, info = snap_depth_edges(img, soft, valid)
    flying = lambda z: np.mean((np.abs(z - 2.0) > 0.2) & (np.abs(z - 4.0) > 0.2))
    assert flying(soft) > 0.02
    assert flying(out) < 0.25 * flying(soft)
    assert np.mean(np.abs(out - d) / d) < np.mean(np.abs(soft - d) / d)
    assert info["changed_px"] > 0 and info["share_changed"] < 0.3


def test_snap_leaves_a_smooth_slanted_surface_alone():
    H, W = 48, 64
    d = np.tile(np.linspace(2.0, 6.0, H, dtype=np.float32)[:, None], (1, W))  # a floor receding from the camera
    img = np.full((H, W, 3), 120, np.uint8)
    out, info = snap_depth_edges(img, d, np.ones_like(d, bool))
    assert info["changed_px"] == 0
    assert np.allclose(out, d)


def test_find_and_flatten_a_noisy_plane():
    W, H = 96, 72
    cam = Camera.from_fov(60.0, W, H)
    # a floor 1.5 m below the camera (y down), seen with noise
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    y = (v - cam.K[1, 2]) / cam.K[1, 1]
    floor = (v > H / 2 + 4)
    d = np.where(floor, 1.5 / np.maximum(y, 1e-6), 8.0).astype(np.float32)   # a far wall above the horizon
    noisy = d * (1 + 0.01 * np.random.default_rng(1).normal(0, 1, d.shape)).astype(np.float32)
    planes = find_planes(noisy, np.ones_like(d, bool), cam.K)
    assert planes and abs(abs(planes[0]["normal"][1]) - 1) < 0.05 or abs(abs(planes[0]["normal"][2]) - 1) < 0.05
    out, info = flatten_planes(noisy, np.ones_like(d, bool), cam.K)
    err = lambda z: float(np.mean(np.abs(z[floor] - d[floor]) / d[floor]))
    assert err(out) < 0.75 * err(noisy)
    assert info["changed_share"] > 0.3


def test_image_pipeline_records_the_corrections():
    from orbis.models.backends import GeometryResult
    from orbis.pipelines.core import Settings, image_to_world_view
    from orbis.world import World

    img, d, soft, valid = _square_scene(blur=1.5)
    cam = Camera.from_fov(60.0, img.shape[1], img.shape[0])

    class Geo:
        def get(self, task):
            return self

        def __call__(self, image, fov_x=None, resolution_level=7):
            return GeometryResult(soft, valid, cam.K, None, True)

    w = World({"mode": "test"})
    image_to_world_view(w, img, Geo(), Settings(depth_edge_snap=True, depth_plane_flatten=True, sky_dilate_px=0,
                                                bg_layer_px=0))
    assert w.meta["depth_edge_snap"][0]["changed_px"] > 0
    assert "planes" in w.meta["depth_plane_flatten"][0]
    w2 = World({"mode": "test"})
    image_to_world_view(w2, img, Geo(), Settings(sky_dilate_px=0, bg_layer_px=0))
    assert "depth_edge_snap" not in w2.meta  # off by default: existing worlds are unchanged


def test_image_accuracy_benchmark_runs_one_shot():
    from benchmarks.image_accuracy import SHOTS, measure_shot

    plain = measure_shot(*SHOTS[0], model="soft")
    snapped = measure_shot(*SHOTS[0], model="soft", snap=True)
    oracle = measure_shot(*SHOTS[0], model="oracle")
    assert oracle["held_out_mean"]["psnr"] > plain["held_out_mean"]["psnr"]
    assert snapped["held_out_mean"]["psnr"] > plain["held_out_mean"]["psnr"]
    assert set(plain["held_out"]) == {"strafe_0.25m", "dolly_0.3m", "turn_12deg", "rise_0.15m"}
