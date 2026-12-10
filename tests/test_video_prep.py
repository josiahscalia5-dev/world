"""Video preparation before reconstruction: keyframes, overlay masks, exposure (VIDEO_ROADMAP V2)."""

import cv2
import numpy as np

from benchmarks.video_scenarios import build
from orbis.pipelines.video_prep import select_keyframes

W, H = 240, 180


def test_blurred_frames_are_not_selected():
    sc = build("blur_dup", n=24, width=W, height=H)
    sel = select_keyframes(sc.frames, max_frames=24)
    assert set(sel.indices).isdisjoint(sc.notes["blurred"])
    assert len(sel.indices) >= 8


def test_duplicates_are_dropped():
    sc = build("blur_dup", n=24, width=W, height=H)
    sel = select_keyframes(sc.frames, max_frames=24)
    dups = sc.notes["duplicates"]
    assert set(dups) <= set(sel.rejected["duplicate"])
    assert set(sel.indices).isdisjoint(dups)


def test_cut_starts_a_new_segment():
    sc = build("cut", n=24, width=W, height=H)
    sel = select_keyframes(sc.frames, max_frames=24)
    k = sc.notes["cut_index"]
    assert len(sel.segments) == 2
    assert sel.segments[0][-1] == k - 1 and sel.segments[1][0] == k
    assert any(i < k for i in sel.indices) and any(i >= k for i in sel.indices)


def test_all_blurry_input_still_returns_frames():
    sc = build("clean", n=12, width=W, height=H)
    kernel = np.full((1, 15), 1 / 15.0, np.float32)
    sel = select_keyframes([cv2.filter2D(f, -1, kernel) for f in sc.frames], max_frames=24)
    assert len(sel.indices) >= 3


def test_short_video_returns_everything_valid():
    sc = build("clean", n=5, width=W, height=H)
    sel = select_keyframes(sc.frames, max_frames=24)
    assert sel.indices == [0, 1, 2, 3, 4]


def test_selection_respects_the_frame_budget():
    sc = build("clean", n=24, width=W, height=H)
    sel = select_keyframes(sc.frames, max_frames=8)
    assert 6 <= len(sel.indices) <= 8
    assert sel.indices == sorted(set(sel.indices))


def test_a_static_hud_does_not_make_moving_frames_look_paused():
    sc = build("hud", n=24, width=W, height=H)
    sel = select_keyframes(sc.frames, max_frames=24)
    assert sel.rejected["duplicate"] == []
    assert len(sel.segments) == 1


def test_keyframes_are_spread_evenly_over_the_motion():
    sc = build("clean", n=24, width=W, height=H)  # constant-speed camera
    sel = select_keyframes(sc.frames, max_frames=12)
    gaps = np.diff(sel.indices)
    assert gaps.max() <= 3, sel.indices


# ---- Task 5: static overlays (HUD) and letterbox ----------------------------------------------------

import pytest

from orbis.pipelines.video_prep import overlay_mask


def _iou(a, b):
    return (a & b).sum() / max((a | b).sum(), 1)


def test_hud_overlay_is_found():
    sc = build("hud", n=24, width=480, height=360)
    ov = overlay_mask(sc.frames)
    assert _iou(ov.mask, sc.masks["hud"][0]) >= 0.8
    bar = int(round(0.08 * 360))
    assert ov.letterbox[:2] == (bar, bar)  # top and bottom bars


def test_clean_video_has_no_overlay():
    sc = build("clean", n=24, width=W, height=H)
    assert overlay_mask(sc.frames).area_frac < 0.005


@pytest.mark.parametrize("name", ["cel", "lowtex"])
def test_flat_shaded_and_low_texture_videos_have_no_overlay(name):
    sc = build(name, n=24, width=W, height=H)
    assert overlay_mask(sc.frames).area_frac < 0.01


def test_tripod_video_has_no_overlay():
    sc = build("clean", n=1, width=W, height=H)
    assert not overlay_mask([sc.frames[0]] * 8).mask.any()


def test_uniform_region_with_moving_edges_is_not_an_overlay():
    rng = np.random.default_rng(0)
    tex = cv2.GaussianBlur((rng.random((H + 60, W + 60, 3)) * 255).astype(np.uint8), (0, 0), 1.5)
    frames = []
    for i in range(12):
        f = tex[3 * i:3 * i + H, 3 * i:3 * i + W].copy()  # the textured background moves 3 px per frame
        x0, y0 = 50 + 3 * i, 30 + 3 * i  # a flat region whose edges move 3 px per frame
        f[y0:y0 + 90, x0:x0 + 110] = (200, 180, 150)
        frames.append(f)
    core = np.zeros((H, W), bool)
    core[63:120, 83:160] = True  # covered by the flat region in every frame
    assert overlay_mask(frames).mask[core].mean() < 0.05


# ---- Task 6: exposure normalization from SfM tracks -------------------------------------------------

from orbis.pipelines.video_prep import apply_gains, exposure_gains


def _tracked_frames(gains, n_points=400, saturate=0.0, seed=0):
    """Frames where every 3D point is a 5x5 patch of albedo x frame gain, plus SfM-style observations."""
    rng = np.random.default_rng(seed)
    side = int(np.ceil(np.sqrt(n_points)))
    albedo = rng.uniform(40, 180, (n_points, 3))
    ys, xs = np.divmod(np.arange(n_points), side)
    uv = np.stack([xs * 8 + 4.5, ys * 8 + 4.5], 1)  # COLMAP pixel centres
    frames, sparse = [], {}
    for f, g in enumerate(gains):
        img = np.zeros((side * 8, side * 8, 3), np.uint8)
        col = np.clip(albedo * g, 0, 255)
        sat = rng.random(n_points) < saturate
        col[sat] = 255
        for p in range(n_points):
            y, x = ys[p] * 8 + 2, xs[p] * 8 + 2
            img[y:y + 5, x:x + 5] = np.round(col[p]).astype(np.uint8)
        frames.append(img)
        sparse[f] = (uv.copy(), np.zeros((n_points, 3)), np.arange(n_points))
    return frames, sparse


def _gauge(g):
    g = np.asarray(g, float)
    return g / np.exp(np.median(np.log(g), axis=0))


def test_known_gains_are_recovered():
    gains = np.random.default_rng(1).uniform(0.75, 1.25, (12, 3))
    frames, sparse = _tracked_frames(gains)
    est = exposure_gains(frames, sparse)
    assert est.shape == (12, 3)
    assert np.abs(est / _gauge(gains) - 1).max() < 0.03


def test_saturated_samples_are_ignored():
    gains = np.random.default_rng(2).uniform(0.75, 1.25, (12, 3))
    frames, sparse = _tracked_frames(gains, saturate=0.2)
    est = exposure_gains(frames, sparse)
    assert np.abs(est / _gauge(gains) - 1).max() < 0.03


def test_constant_exposure_is_a_no_op():
    frames, sparse = _tracked_frames(np.ones((12, 3)))
    est = exposure_gains(frames, sparse)
    assert np.abs(est - 1).max() < 0.01
    assert all(np.array_equal(a, b) for a, b in zip(apply_gains(frames, est), frames))


def test_frames_with_too_few_tracks_keep_gain_one():
    gains = np.random.default_rng(3).uniform(0.75, 1.25, (12, 3))
    frames, sparse = _tracked_frames(gains)
    uv, xyz, pid = sparse[5]
    sparse[5] = (uv[:10], xyz[:10], pid[:10])
    est = exposure_gains(frames, sparse)
    assert np.allclose(est[5], 1.0)


def test_apply_gains_divides_out_the_exposure():
    frames, _ = _tracked_frames(np.ones((2, 3)), n_points=16)
    out = apply_gains(frames, np.array([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]]))
    assert np.array_equal(out[0], frames[0])
    assert np.abs(out[1].astype(int) - np.round(frames[1] / 2.0)).max() <= 1
