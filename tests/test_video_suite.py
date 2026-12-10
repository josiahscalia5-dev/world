"""Video benchmark suite: shared metrics, ground-truth scenarios and the runner (VIDEO_ROADMAP V1)."""

import numpy as np

from benchmarks.synthetic import camera_track, make_room, render_sequence
from benchmarks.video_metrics import reconstruction_metrics, umeyama
from orbis.camera import Camera, yaw_pitch_pose
from orbis.geometry.backproject import depth_to_points
from orbis.world import MeshData, View, World


def _rot(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])


def test_umeyama_recovers_a_similarity():
    rng = np.random.default_rng(0)
    src = rng.normal(size=(50, 3))
    R, s, t = _rot(30), 1.7, np.array([1.0, 2.0, 3.0])
    dst = s * src @ R.T + t
    s2, R2, t2 = umeyama(src, dst)
    assert abs(s2 - s) < 1e-6 and np.abs(R2 - R).max() < 1e-6 and np.abs(t2 - t).max() < 1e-6


def _perfect_world(cams):
    frames, depths = render_sequence(make_room(0), cams)
    w = World({"mode": "video-to-world"})
    pts = []
    for i, (c, f, d) in enumerate(zip(cams, frames, depths)):
        valid = np.isfinite(d)
        w.views.append(View(i, c, f, d.astype(np.float32), valid, "captured"))
        pts.append(depth_to_points(np.where(valid, d, 1.0), c)[valid])
    P = np.concatenate(pts).astype(np.float32)
    w.mesh = MeshData(P, np.zeros((0, 3), np.int64), np.zeros_like(P))
    return w, depths


def test_perfect_reconstruction_scores_perfectly():
    cams = camera_track(6, 240, 180)  # < 400k points: the metric subsamples larger reconstructions
    w, depths = _perfect_world(cams)
    m = reconstruction_metrics(w, cams, depths)
    assert m["registered"] == 6
    assert m["pose_ate_rmse_m"] < 1e-6 and m["scale_error"] < 1e-6
    assert m["depth_absrel"] < 1e-6 and m["depth_delta1"] == 1.0
    assert m["chamfer_comp_m"] < 1e-6 and m["fscore@10cm"] > 0.99


def test_degenerate_trajectory_does_not_produce_nan():
    # a tripod pan: every camera centre is the same, so a similarity cannot be fitted from centres
    cams = [Camera.from_fov(70.0, 160, 120, yaw_pitch_pose([0, 0, 0], yaw, 0)) for yaw in (0, 20, 40, 60)]
    w, depths = _perfect_world(cams)
    m = reconstruction_metrics(w, cams, depths)
    assert all(np.isfinite(v) for v in m.values() if isinstance(v, float))
    assert m["pose_ate_rmse_m"] < 1e-6 and m["depth_absrel"] < 1e-6


# ---- Task 2: ground-truth scenarios ---------------------------------------------------------------

import cv2
import pytest

from benchmarks.video_scenarios import SCENARIOS, build


@pytest.mark.parametrize("name", SCENARIOS)
def test_every_scenario_builds_consistent_sequences(name):
    sc = build(name, n=8, width=160, height=120)
    assert sc.name == name and len(sc.frames) == len(sc.cams) == len(sc.depths) == 8
    for f, d in zip(sc.frames, sc.depths):
        assert f.dtype == np.uint8 and f.shape == (120, 160, 3) and d.shape == (120, 160)
    for masks in sc.masks.values():
        assert len(masks) == 8 and all(m.shape == (120, 160) and m.dtype == bool for m in masks)


def test_hud_mask_covers_the_overlays_only():
    sc = build("hud", n=6, width=160, height=120)
    clean = build("clean", n=6, width=160, height=120)
    m = sc.masks["hud"][0]
    assert all((h == m).all() for h in sc.masks["hud"])  # a static overlay
    assert m[: int(0.08 * 120)].all() and m[-int(0.08 * 120):].all()  # letterbox bars
    assert 0.16 < m.mean() < 0.25
    for f, c, h in zip(sc.frames, clean.frames, sc.masks["hud"]):
        assert (f[~h] == c[~h]).all() and (f[h] != c[h]).any(axis=-1).mean() > 0.5


def test_dynamic_mask_marks_the_moving_box_in_front_of_the_room():
    sc = build("moving_object", n=8, width=160, height=120)
    clean = build("clean", n=8, width=160, height=120)
    dyn = sc.masks["dynamic"]
    assert sum(m.any() for m in dyn) >= 4
    for d, c, m in zip(sc.depths, clean.depths, dyn):
        assert (d[m] < c[m] - 0.01).all()  # the box occludes the room
        assert np.allclose(d[~m], c[~m])
    lo = np.array(sc.notes["box_lo"])
    assert lo.shape == (8, 3) and np.ptp(lo[:, 0]) > 2.0  # it really moves


def test_rotation_track_has_no_translation():
    sc = build("rotation", n=8, width=160, height=120)
    centres = np.array([c.center for c in sc.cams])
    assert np.ptp(centres, axis=0).max() < 1e-9
    assert np.degrees(np.arccos(np.clip(sc.cams[0].forward @ sc.cams[-1].forward, -1, 1))) > 80


def _hsv_hist(img):
    h = cv2.calcHist([cv2.cvtColor(img, cv2.COLOR_RGB2HSV)], [0, 1], None, [30, 32], [0, 180, 0, 256])
    return cv2.normalize(h, h).flatten()


def test_cut_switches_rooms():
    sc = build("cut", n=8, width=160, height=120)
    k = sc.notes["cut_index"]
    d = lambda a, b: cv2.compareHist(_hsv_hist(sc.frames[a]), _hsv_hist(sc.frames[b]), cv2.HISTCMP_BHATTACHARYYA)
    assert 0 < k < 8
    assert d(k - 1, k) > 2 * max(d(k - 2, k - 1), d(k, k + 1))


def test_blur_dup_and_exposure_record_what_was_applied():
    bd = build("blur_dup", n=24, width=160, height=120)
    assert bd.notes["blurred"] and bd.notes["duplicates"]
    src = bd.notes["duplicates"][0] - 1
    assert all((bd.frames[i] == bd.frames[src]).all() for i in bd.notes["duplicates"])
    ex = build("exposure", n=8, width=160, height=120)
    g = np.array(ex.notes["gains"])
    assert g.shape == (8,) and g.max() / g.min() > 1.5


# ---- Task 3: the suite runner ---------------------------------------------------------------------

import json

import benchmarks.run_video_suite as suite
from benchmarks.video_scenarios import Scenario
from orbis.geometry.gaussians import GaussianCloud


def _tiny_scenario(name="hud", n=4, w=160, h=120):
    cams = camera_track(n, w, h)
    frames, depths = render_sequence(make_room(0), cams)
    hud = np.zeros((h, w), bool)
    hud[:10] = True  # a letterbox bar
    return Scenario(name, frames, cams, depths, {"hud": [hud.copy() for _ in frames]},
                    {"box_lo": [[-1.5, 0.3, 0.2], [1.0, 0.3, 0.2]], "box_size": [0.4, 1.15, 0.4]})


def _splats(means, view_id, pix):
    n = len(means)
    return GaussianCloud(np.asarray(means, np.float32), np.full((n, 3), 0.01, np.float32),
                         np.tile(np.array([1, 0, 0, 0], np.float32), (n, 1)), np.ones(n, np.float32),
                         np.full((n, 3), 0.5, np.float32), np.asarray(view_id, np.int32),
                         np.asarray(pix, np.int64), np.full(n, -1, np.int16))


def test_suite_records_failures_instead_of_crashing(monkeypatch):
    monkeypatch.setattr(suite, "build", lambda name, n=24: _tiny_scenario(name, n))

    def boom(*a, **k):
        raise RuntimeError("SfM failed")

    monkeypatch.setattr(suite, "video_to_world", boom)
    r = suite.run_scenario("rotation", models=None, settings=None, n=4)
    assert r["status"] == "failed"
    assert "SfM failed" in r["error"]
    assert isinstance(r["seconds"], float)


def test_hud_and_ghost_counts(monkeypatch):
    sc = _tiny_scenario()
    world, _ = _perfect_world(sc.cams)  # estimated cameras == ground truth: the Sim(3) is the identity
    W = 160
    hud_pix = [2 * W + 5, 5 * W + 80, 9 * W + 150]  # rows 2, 5, 9: inside the 10-row bar
    clean_pix = 60 * W + 80
    world.gaussians = GaussianCloud.concat([
        _splats([[0.0, -1.0, 3.0]] * 3, [0, 1, 2], hud_pix),  # HUD pixels lifted into the room
        _splats([[0.0, 1.0, 0.4],  # inside the box's swept volume
                 [-1.2, 0.5, 0.64]],  # 4 cm beyond its side: inside the 5 cm padding
                [1, 2], [clean_pix] * 2),
        _splats([[0.0, 1.49, 0.4],  # floor under the swept volume: static, not a ghost
                 [2.0, 0.0, 3.4]],  # far wall
                [0, 3], [clean_pix] * 2),
    ])
    monkeypatch.setattr(suite, "build", lambda name, n=24: sc)
    monkeypatch.setattr(suite, "video_to_world", lambda *a, **k: world)
    r = suite.run_scenario("hud", models=None, settings=None, n=4)
    assert r["status"] == "ok", r.get("error")
    assert r["hud_gaussians"] == 3
    assert r["ghost_gaussians"] == 2
    assert r["pose_ate_rmse_m"] < 1e-6


def test_cli_writes_results_after_every_scenario(monkeypatch, tmp_path):
    out = tmp_path / "suite.json"
    seen = []

    def fake_run(name, models, settings, prep=None, n=24):
        if seen:  # the first scenario's result is on disk before the second one starts
            assert json.loads(out.read_text())["scenarios"][seen[0]]["status"] == "ok"
        seen.append(name)
        return {"status": "ok", "seconds": 0.0}

    monkeypatch.setattr(suite, "run_scenario", fake_run)
    monkeypatch.setattr(suite, "_models_and_settings", lambda: (None, None))
    suite.main(["--scenarios", "clean,hud", "--out", str(out), "--frames", "4"])
    data = json.loads(out.read_text())
    assert seen == ["clean", "hud"] and set(data["scenarios"]) == {"clean", "hud"}


def test_reference_frames_show_the_scene_without_overlay_flicker_or_blur():
    hud = build("hud", n=8, width=160, height=120)
    m = hud.masks["hud"][0]
    assert all(not np.array_equal(f[m], r[m]) and np.array_equal(f[~m], r[~m]) for f, r in zip(hud.frames, hud.reference))
    clean = build("clean", n=8, width=160, height=120)
    assert all(np.array_equal(a, b) for a, b in zip(build("exposure", n=8, width=160, height=120).reference, clean.frames))
    bd = build("blur_dup", n=24, width=160, height=120)
    i = bd.notes["blurred"][0]
    assert np.array_equal(bd.reference[i], build("clean", n=24, width=160, height=120).frames[i])


def test_reference_of_a_paused_frame_is_the_view_from_the_paused_camera():
    bd = build("blur_dup", n=24, width=160, height=120)
    d0 = bd.notes["duplicates"][0] - 1
    for i in bd.notes["duplicates"]:  # the camera stood still at d0: that is what the scene looks like there
        assert bd.cams[i] is bd.cams[d0]
        assert np.array_equal(bd.reference[i], bd.reference[d0])


def test_reference_psnr_ignores_masked_pixels_and_a_global_gain(monkeypatch):
    sc = _tiny_scenario()  # HUD = the top 10 rows
    world, _ = _perfect_world(sc.cams)
    world.meta["holdout_views"] = [1, 3]

    def render(gaussians, cam):
        vid = next(v.id for v in world.views if v.camera is cam)
        img = sc.frames[vid].astype(np.float64) / 255 * 0.8  # a darker but otherwise exact rendering
        img[:10] = 1.0  # wrong where the HUD is
        return img, None, np.ones(img.shape[:2])

    monkeypatch.setattr(suite, "render_gaussians", render)
    assert suite.holdout_reference_psnr(world, sc.frames, sc.masks) > 40
    assert suite.holdout_reference_psnr(world, sc.frames, {}) < 30  # the HUD rows count without the mask
