"""Automatic lens check (orbis/correct/lens_check.py). Written by Claude Duet."""
import numpy as np

import orbis.correct.lens_check as lc
from orbis.camera import Camera
from orbis.models.backends import GeometryResult


def _sfm(f, n=6, W=64, H=48):
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])
    poses = {}
    for i in range(n):
        T = np.eye(4)
        T[0, 3] = 0.1 * i
        poses[i] = T
    return poses, K, {i: (np.zeros((0, 2)), np.zeros((0, 3)), np.zeros(0, np.int64)) for i in range(n)}, None, None


def _geo(img, fov_x=None, resolution_level=7):
    H, W = img.shape[:2]
    return GeometryResult(np.ones((H, W), np.float32), np.ones((H, W), bool), np.eye(3), None, True)


def test_parabola_min():
    assert abs(lc._parabola_min([1, 2, 3], [4, 1, 4]) - 2) < 1e-9
    assert lc._parabola_min([1, 2, 3], [1, 4, 1]) is None


def test_disagreement_is_zero_for_a_consistent_plane():
    W, H, f = 64, 48, 60.0
    poses, K, _, _, _ = _sfm(f, 3, W, H)
    depths, sparse = {}, {}
    for i, T in poses.items():
        cam = Camera(K, T, W, H)
        depths[i] = (np.full((H, W), 2.0, np.float32), np.ones((H, W), bool))
        P = np.array([[x, y, 2.0] for x in np.linspace(-0.5, 0.8, 5) for y in np.linspace(-0.4, 0.4, 4)])
        uv, _ = cam.project(P)
        sparse[i] = (uv, P, np.arange(len(P)))
    d = lc.disagreement(poses, K, sparse, {i: (0.5 * d, v) for i, (d, v) in depths.items()}, W, H, gap=1, stride=3)
    assert d is not None and d < 1e-3


def test_check_lens_moves_to_the_better_focal(monkeypatch):
    frames = [np.zeros((48, 64, 3), np.uint8)] * 6
    true_f = 66.0
    monkeypatch.setattr(lc, "disagreement", lambda poses, K, *a, **k: 0.01 + 1e-4 * (K[0, 0] - true_f) ** 2)
    sfm, preds, rep = lc.check_lens(frames, _sfm(60.0), _sfm, _geo, 7, log=lambda *a: None)
    assert rep["changed"] and abs(sfm[1][0, 0] - true_f) < 0.5
    assert set(preds) <= set(range(6))


def test_check_lens_keeps_sfm_focal_without_a_clear_gain(monkeypatch):
    frames = [np.zeros((48, 64, 3), np.uint8)] * 6
    monkeypatch.setattr(lc, "disagreement", lambda poses, K, *a, **k: 0.01 + 1e-7 * (K[0, 0] - 61.0) ** 2)
    sfm, _, rep = lc.check_lens(frames, _sfm(60.0), _sfm, _geo, 7, log=lambda *a: None)
    assert not rep["changed"] and sfm[1][0, 0] == 60.0


def test_check_lens_survives_failed_reruns(monkeypatch):
    frames = [np.zeros((48, 64, 3), np.uint8)] * 6

    def boom(f):
        raise RuntimeError("SfM failed: test")
    monkeypatch.setattr(lc, "disagreement", lambda *a, **k: 0.01)
    sfm, _, rep = lc.check_lens(frames, _sfm(60.0), boom, _geo, 7, log=lambda *a: None)
    assert not rep["changed"] and sfm[1][0, 0] == 60.0
