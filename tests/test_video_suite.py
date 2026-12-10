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
