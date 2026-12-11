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


# ---- Task 7: preparation wired into video_to_world (SfM and geometry replaced by ground truth) -------

from pathlib import Path
from types import SimpleNamespace

import pycolmap
from PIL import Image

import orbis.pipelines.video as video
from benchmarks.run_video_suite import count_hud_gaussians
from benchmarks.video_scenarios import Scenario
from orbis.config import Config
from orbis.geometry.backproject import depth_to_points
from orbis.pipelines.video_prep import VideoPrep


class _GroundTruth:
    """Stands in for COLMAP and the geometry model: answers with the scenario's exact cameras and depths for
    whichever scenario frame it is shown (frames may be subsampled or exposure-normalized by then)."""

    def __init__(self, sc):
        self.sc = sc
        self.stack = np.stack([f.astype(np.float32) for f in sc.frames])
        self.sfm_frames = None

    def _crop(self, frame):
        """The geometry model may be shown the frame with letterbox bars cropped off (overlay-free depth input):
        the offsets of `frame` inside a full frame, assuming bars of equal size on opposite sides."""
        (H, W), (h, w) = self.stack.shape[1:3], frame.shape[:2]
        return (H - h) // 2, (W - w) // 2, h, w

    def which(self, frame):
        t, l, h, w = self._crop(frame)
        return int(np.argmin(np.abs(self.stack[:, t:t + h, l:l + w] - frame.astype(np.float32)).mean(axis=(1, 2, 3))))

    def run_sfm(self, frames, work, log=print, mask=None, focal=None):
        self.sfm_frames = [self.which(f) for f in frames]
        rng = np.random.default_rng(0)
        poses, sparse, pts = {}, {}, []
        for i, o in enumerate(self.sfm_frames):
            cam, d = self.sc.cams[o], self.sc.depths[o]
            ok = np.isfinite(d) if mask is None else np.isfinite(d) & ~mask
            ys, xs = np.nonzero(ok)
            k = rng.choice(len(ys), 300, replace=False)
            P = depth_to_points(np.where(np.isfinite(d), d, 1.0), cam)[ys[k], xs[k]]
            poses[i] = cam.c2w.copy()
            sparse[i] = (np.stack([xs[k] + 0.5, ys[k] + 0.5], 1), P, np.arange(300) + 1000 * o)
            pts.append(P)
        P = np.concatenate(pts)
        return poses, self.sc.cams[0].K.copy(), sparse, P, np.full((len(P), 3), 0.5)

    def geometry(self, frame, fov_x=None, resolution_level=None):
        t, l, h, w = self._crop(frame)
        d = self.sc.depths[self.which(frame)][t:t + h, l:l + w]
        return SimpleNamespace(depth=np.where(np.isfinite(d), d, np.inf).astype(np.float32), valid=np.isfinite(d))


def _reconstruct(monkeypatch, sc, prep, log=lambda *a: None):
    gt = _GroundTruth(sc)
    monkeypatch.setattr(video, "run_sfm", gt.run_sfm)
    world = video.video_to_world(sc.name, SimpleNamespace(get=lambda name: gt.geometry), Config().settings,
                                 frames=sc.frames, log=log, prep=prep)
    return world, gt


def test_overlay_pixels_never_become_geometry(monkeypatch):
    sc = build("hud", n=12, width=W, height=H)
    without, _ = _reconstruct(monkeypatch, sc, prep=None)
    assert count_hud_gaussians(without, sc.masks["hud"]) > 0  # the HUD is lifted into the room without prep
    world, _ = _reconstruct(monkeypatch, sc, prep=VideoPrep())
    assert count_hud_gaussians(world, sc.masks["hud"]) == 0
    meta = world.meta["video_prep"]
    bar = int(round(0.08 * H))
    assert meta["overlay_area"] > 0.15 and meta["letterbox"][:2] == [bar, bar]


def test_sfm_masks_are_written(monkeypatch, tmp_path):
    seen = {}

    def extract(db, img_dir, camera_mode=None, reader_options=None, device=None, **kw):
        seen["mask_path"] = reader_options.mask_path

    monkeypatch.setattr(pycolmap, "extract_features", extract)
    monkeypatch.setattr(pycolmap, "match_exhaustive", lambda *a, **k: None)
    monkeypatch.setattr(pycolmap, "incremental_mapping", lambda *a, **k: {})
    mask = np.zeros((H, W), bool)
    mask[:20] = True
    mask[100:110, 50:90] = True
    with pytest.raises(RuntimeError):
        video.run_sfm([np.full((H, W, 3), 128, np.uint8)] * 3, tmp_path, log=lambda *a: None, mask=mask)
    assert Path(seen["mask_path"]) == tmp_path / "masks"
    for i in range(3):  # COLMAP's convention: <image file name>.png, black = no features
        m = np.asarray(Image.open(tmp_path / "masks" / f"{i:04d}.png.png"))
        assert np.array_equal(m == 0, mask)


def test_after_a_cut_the_reconstructed_segment_gets_the_whole_frame_budget():
    from orbis.pipelines.video_prep import prepare_frames
    sc = build("cut", n=24, width=W, height=H)  # frames 0-11 in room A, 12-23 in room B
    _, keep, _, info = prepare_frames(sc.frames, VideoPrep(overlay=False, exposure=False), max_frames=12,
                                      log=lambda *a: None)
    assert info["segments"] == [[0, 11], [12, 23]]
    assert len(keep) == 12  # not the segment's share of a budget split over places that are not reconstructed
    assert all(k < 12 for k in keep) or all(k >= 12 for k in keep)


def test_cut_reconstructs_the_largest_segment_and_says_so(monkeypatch):
    full = build("cut", n=12, width=W, height=H)  # frames 0-5 in room A, 6-11 in room B
    keep = list(range(9))  # six frames of room A, three of room B
    sc = Scenario("cut", [full.frames[i] for i in keep], [full.cams[i] for i in keep], [full.depths[i] for i in keep])
    logs = []
    world, gt = _reconstruct(monkeypatch, sc, prep=VideoPrep(), log=logs.append)
    assert gt.sfm_frames == [0, 1, 2, 3, 4, 5]
    assert any("segment" in m for m in logs)
    assert sorted(v.id for v in world.views) == [0, 1, 2, 3, 4, 5]


def test_view_ids_stay_the_input_frame_numbers_after_keyframe_selection(monkeypatch):
    sc = build("blur_dup", n=24, width=W, height=H)
    world, gt = _reconstruct(monkeypatch, sc, prep=VideoPrep())
    ids = sorted(v.id for v in world.views)
    assert set(ids).isdisjoint(sc.notes["duplicates"])  # dropped frames leave gaps: ids are input frame numbers
    assert set(ids) & set(sc.notes["blurred"]) == set(world.meta["video_prep"]["geometry_only"])
    assert ids == sorted(gt.sfm_frames) and set(world.gaussians.view_id.tolist()) <= set(ids)


def test_video2world_prepares_frames_unless_told_not_to(monkeypatch, tmp_path):
    import orbis.orchestrator as orchestrator
    from orbis import cli

    calls = []

    class FakeEngine:
        def __init__(self, cfg):
            pass

        def run(self, kind, out, **kw):
            calls.append((kind, kw))
            return {"job_id": "j", "status": "ok"}

    monkeypatch.setattr(orchestrator, "Engine", FakeEngine)
    cli.main(["video2world", "clip.mp4", "--out", str(tmp_path)])
    cli.main(["video2world", "clip.mp4", "--out", str(tmp_path), "--no-prep"])
    assert [k for k, _ in calls] == ["video2world", "video2world"]
    assert calls[0][1]["prep"] is True and calls[1][1]["prep"] is False


def test_load_frames_samples_candidates_and_keeps_short_videos_whole(tmp_path):
    from orbis.pipelines.video import load_frames
    folder = tmp_path / "frames"
    folder.mkdir()
    for i in range(30):
        Image.fromarray(np.full((40, 60, 3), i * 8, np.uint8)).save(folder / f"{i:03d}.png")
    assert len(load_frames(str(folder), max_frames=5)) == 5
    assert len(load_frames(str(folder), max_frames=5, candidates=4)) == 20
    got = load_frames(str(folder), max_frames=24, candidates=4)  # asks for 96: every frame once, in order
    assert [int(f[0, 0, 0]) for f in got] == [i * 8 for i in range(30)]
    clip = tmp_path / "clip.avi"
    out = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"MJPG"), 10, (60, 40))
    for i in range(10):
        out.write(np.full((40, 60, 3), i * 20, np.uint8))
    out.release()
    assert len(load_frames(str(clip), max_frames=24, candidates=4)) == 10


def test_blurred_frames_fill_a_budget_the_sharp_frames_cannot_as_geometry_only():
    from orbis.pipelines.video_prep import prepare_frames
    sc = build("blur_dup", n=24, width=W, height=H)
    blurred, dups = sc.notes["blurred"], sc.notes["duplicates"]
    plain = VideoPrep(overlay=False, exposure=False)
    _, keep, _, info = prepare_frames(sc.frames, plain, max_frames=24, log=lambda *a: None)
    assert info["geometry_only"] == blurred  # no sharp frame can take their place: they still give depth
    assert keep == [i for i in range(24) if i not in dups]
    _, keep, _, info = prepare_frames(sc.frames, plain, max_frames=8, log=lambda *a: None)
    assert info["geometry_only"] == [] and len(keep) == 8 and not set(keep) & set(blurred)


def test_geometry_only_frames_add_depth_but_no_colour(monkeypatch):
    sc = build("blur_dup", n=24, width=W, height=H)
    world, gt = _reconstruct(monkeypatch, sc, prep=VideoPrep(overlay=False, exposure=False))
    geo = set(world.meta["video_prep"]["geometry_only"])
    assert geo and geo <= set(gt.sfm_frames)
    assert geo <= {v.id for v in world.views if v.kind == "captured"}  # fused: depth, TSDF, memory
    assert not geo & set(np.unique(world.gaussians.view_id).tolist())  # no splat colour from a blurred frame
    assert not geo & set(np.unique(world.mesh.face_view).tolist())  # nor texture
    assert not geo & set(world.meta["holdout_views"])  # held-out frames are sharp
