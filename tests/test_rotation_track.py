"""Rotation-only fallback for video-to-world (Claude Duet, video V3): a camera turning in place gives SfM nothing
to triangulate, so cameras come from frame-to-frame homographies and the depth model sets the geometry."""

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from benchmarks.video_metrics import reconstruction_metrics
from benchmarks.video_scenarios import build
from orbis.config import Config
from orbis.pipelines import video
from orbis.pipelines.rotation_track import track_rotations

W, H = 320, 240


def _rot_err_deg(A, B):
    return float(np.degrees(np.arccos(np.clip((np.trace(A.T @ B) - 1) / 2, -1, 1))))


def _exact_pan(n=7, w=360, h=270, fov=70.0):
    """Views of one textured plane at infinity, related by exact rotation homographies."""
    rng = np.random.default_rng(0)
    src = np.zeros((1000, 1400, 3), np.uint8)
    for _ in range(700):
        cv2.circle(src, tuple(int(x) for x in rng.integers(0, [1400, 1000])), int(rng.integers(4, 28)),
                   tuple(int(x) for x in rng.integers(0, 255, 3)), -1)
    f = 0.5 * w / np.tan(np.radians(fov / 2))
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
    Ks = np.array([[f, 0, 700], [0, f, 500], [0, 0, 1.0]])
    frames, Rs = [], []
    for i in range(n):
        a, b = np.radians(4 * i), np.radians(i)
        Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        Rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
        R = Ry @ Rx
        frames.append(cv2.warpPerspective(src, Ks @ R @ np.linalg.inv(K), (w, h), flags=cv2.WARP_INVERSE_MAP))
        Rs.append(R)
    return frames, Rs, K


@pytest.mark.parametrize("given", [True, False])
def test_rotations_and_focal_are_recovered(given):
    frames, Rs, K = _exact_pan()
    r = track_rotations(frames, K=K if given else None, log=lambda *a: None)
    assert r["registered"] == list(range(len(frames))) and r["plausible"]
    assert abs(r["K"][0, 0] / K[0, 0] - 1) < 0.02
    for j, M in r["poses"].items():
        assert np.abs(M[:3, 3]).max() == 0
        assert _rot_err_deg(Rs[j], M[:3, :3]) < 0.3


def test_a_moving_camera_is_not_taken_for_a_rotation():
    sc = build("clean", n=8, width=W, height=H)
    try:
        r = track_rotations(sc.frames, log=lambda *a: None)
    except RuntimeError:
        return  # no two frames even matched as a homography
    assert not r["plausible"], (r["median_inlier_ratio"], r["focal_residual"])


class _NoPoints:
    """COLMAP stand-in that fails the way a pure rotation does, plus ground-truth depth with a per-frame scale
    error (a monocular model's scale drifts from frame to frame)."""

    def __init__(self, sc, scale_noise=0.15):
        self.sc = sc
        self.stack = np.stack([f.astype(np.float32) for f in sc.frames])
        self.noise = 1 + np.random.default_rng(1).uniform(-scale_noise, scale_noise, len(sc.frames))

    def run_sfm(self, frames, work, log=print, mask=None):
        raise RuntimeError("SfM failed: the largest model registered 5 frames but kept only 0 3D points")

    def geometry(self, frame, fov_x=None, resolution_level=None):
        i = int(np.argmin(np.abs(self.stack - frame.astype(np.float32)).mean(axis=(1, 2, 3))))
        d = self.sc.depths[i] * self.noise[i]
        return SimpleNamespace(depth=np.where(np.isfinite(d), d, np.inf).astype(np.float32), valid=np.isfinite(d))


def _run(monkeypatch, sc, **kw):
    fake = _NoPoints(sc)
    monkeypatch.setattr(video, "run_sfm", fake.run_sfm)
    return video.video_to_world(sc.name, SimpleNamespace(get=lambda name: fake.geometry), Config().settings,
                                frames=sc.frames, log=lambda *a: None, **kw)


def test_rotation_clip_now_makes_a_world(monkeypatch):
    sc = build("rotation", n=12, width=W, height=H)
    world = _run(monkeypatch, sc)
    assert world.meta["rotation_only"] is True and world.meta["tracking"] == "rotation"
    kinds = [i["kind"] for i in world.meta["sfm_quality"]["issues"]]
    assert "rotation_only" in kinds and "low_parallax" not in kinds
    ids = [v.id for v in world.views]
    assert len(ids) == 12 and len(world.mesh.faces) > 1000
    R0 = sc.cams[0].c2w[:3, :3]  # world frame = first camera
    for v in world.views:
        assert _rot_err_deg(R0.T @ sc.cams[v.id].c2w[:3, :3], v.camera.c2w[:3, :3]) < 1.0
    m = reconstruction_metrics(world, sc.cams, sc.depths)
    # per-frame depth scales are chained to frame 0, whose own scale (1.06 here) is unknowable without SfM points
    assert m["depth_absrel"] < 0.12 and m["depth_delta1"] > 0.95


def test_chaining_removes_the_per_frame_scale_drift(monkeypatch):
    sc = build("rotation", n=12, width=W, height=H)
    world = _run(monkeypatch, sc)
    ratios = []
    for v in world.views:
        g = sc.depths[v.id]
        m = np.isfinite(g) & v.valid & np.isfinite(v.depth)
        ratios.append(np.median(v.depth[m] / g[m]))
    assert np.ptp(ratios) < 0.03  # the injected noise spans about 0.3


def test_fallback_can_be_turned_off(monkeypatch):
    sc = build("rotation", n=6, width=W, height=H)
    with pytest.raises(RuntimeError, match="3D points$"):
        _run(monkeypatch, sc, fallback_tracking=False)


def test_a_moving_clip_is_not_tracked_as_a_rotation(monkeypatch):
    sc = build("clean", n=8, width=W, height=H)
    world = _run(monkeypatch, sc)  # the flow + depth tracker takes it instead (tests/test_flow_track.py)
    assert world.meta["tracking"] == "flow" and world.meta["rotation_only"] is False
