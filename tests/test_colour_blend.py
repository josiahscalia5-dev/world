"""Multi-view splat colour blending (orbis/correct/colour_blend.py, Claude Duet round 5)."""

import numpy as np

from orbis.camera import Camera, look_at
from orbis.correct.colour_blend import BlendFrame, blend_colours, frame_sharpness

H, W = 48, 64


def _texture(x, y):
    """True colour of the wall z=4 at world (x, y): a smooth two-tone pattern."""
    r = 0.5 + 0.3 * np.sin(3 * x)
    g = 0.5 + 0.3 * np.cos(2 * y)
    b = np.full_like(x, 0.4)
    return np.stack([r, g, b], -1)


def _frame(eye, noise, rng, occluder=False):
    cam = Camera.from_fov(70.0, W, H, look_at(np.asarray(eye, float), np.array([0.0, 0.0, 4.0])))
    rays_o, rays_d = cam.center, None
    ys, xs = np.mgrid[0:H, 0:W] + 0.5
    pix = np.stack([xs.ravel(), ys.ravel(), np.ones(H * W)], 1)
    d_cam = (np.linalg.inv(cam.K) @ pix.T).T
    d_w = (cam.c2w[:3, :3] @ d_cam.T).T
    t = (4.0 - rays_o[2]) / d_w[:, 2]
    P = rays_o + t[:, None] * d_w
    img = _texture(P[:, 0], P[:, 1]).reshape(H, W, 3)
    depth = (t * d_cam[:, 2]).reshape(H, W)
    if occluder:  # a red box 1 m in front of the camera covers the middle of the frame
        img[12:36, 16:48] = (1.0, 0.0, 0.0)
        depth[12:36, 16:48] = 1.0
    img = np.clip(img + rng.normal(0, noise, img.shape), 0, 1)
    return BlendFrame(cam, img.astype(np.float32), depth.astype(np.float32), np.ones((H, W), bool))


def _wall_points(n, rng):
    x = rng.uniform(-0.8, 0.8, n)
    y = rng.uniform(-0.6, 0.6, n)
    return np.stack([x, y, np.full(n, 4.0)], 1), _texture(x, y)


def test_blending_reduces_colour_noise():
    rng = np.random.default_rng(0)
    frames = [_frame((dx, dy, 0.0), 0.08, rng) for dx in (-0.3, 0.0, 0.3) for dy in (-0.2, 0.2)]
    P, truth = _wall_points(2000, rng)
    single = np.clip(truth + rng.normal(0, 0.08, truth.shape), 0, 1).astype(np.float32)  # one frame's colour
    out, st = blend_colours(P, single, frames)
    assert st["share_blended"] > 0.95 and st["mean_views"] > 4
    err_before = np.abs(single - truth).mean()
    err_after = np.abs(out - truth).mean()
    assert err_after < 0.6 * err_before


def test_occluded_frame_is_left_out():
    rng = np.random.default_rng(1)
    clean = [_frame((dx, 0.0, 0.0), 0.0, rng) for dx in (-0.3, 0.3)]
    blocked = _frame((0.0, 0.0, 0.0), 0.0, rng, occluder=True)
    P = np.array([[0.0, 0.0, 4.0], [0.1, -0.05, 4.0]])
    truth = _texture(P[:, 0], P[:, 1]).astype(np.float32)
    out, _ = blend_colours(P, np.zeros_like(truth), clean + [blocked])
    assert np.abs(out - truth).max() < 0.03          # no red from the box that hides the wall in one frame


def test_unseen_splats_keep_their_colour_and_empty_inputs():
    rng = np.random.default_rng(2)
    frames = [_frame((0.0, 0.0, 0.0), 0.0, rng)]
    P = np.array([[0.0, 0.0, -3.0], [50.0, 0.0, 4.0]])   # behind the camera, far outside the view
    c = np.array([[0.1, 0.2, 0.3], [0.9, 0.8, 0.7]], np.float32)
    out, st = blend_colours(P, c, frames)
    assert np.allclose(out, c) and st["share_blended"] == 0.0
    out2, st2 = blend_colours(np.zeros((0, 3)), np.zeros((0, 3)), frames)
    assert out2.shape == (0, 3) and st2["share_blended"] == 0.0


def test_chunking_gives_the_same_result():
    rng = np.random.default_rng(3)
    frames = [_frame((dx, 0.0, 0.0), 0.05, rng) for dx in (-0.2, 0.0, 0.2)]
    P, truth = _wall_points(500, rng)
    a, _ = blend_colours(P, truth.astype(np.float32), frames, chunk=10_000)
    b, _ = blend_colours(P, truth.astype(np.float32), frames, chunk=37)
    assert np.allclose(a, b)


def test_sharpness_prefers_the_sharp_frame():
    rng = np.random.default_rng(4)
    sharp = rng.uniform(0, 1, (40, 40)).astype(np.float32)
    blurred = (sharp + np.roll(sharp, 1, 0) + np.roll(sharp, 1, 1) + np.roll(sharp, 1, (0, 1))) / 4
    assert frame_sharpness(sharp) > 3 * frame_sharpness(blurred)
