"""SfM results with an impossible lens are rejected (orbis/pipelines/video.py run_sfm). Written by Claude Duet."""
import numpy as np
import pycolmap
import pytest

import orbis.pipelines.video as video


def _fake_colmap(monkeypatch, focal):
    class Cam:
        def calibration_matrix(self):
            return np.array([[focal, 0, 80], [0, focal, 24], [0, 0, 1]])

    class Im:
        has_pose, name, camera_id, points2D = True, "0000.png", 1, []

        def cam_from_world(self):
            return type("T", (), {"matrix": lambda self: np.eye(4)[:3]})()

    class Rec:
        images, cameras, points3D = {1: Im()}, {1: Cam()}, {}

        def num_reg_images(self):
            return 2

        def num_points3D(self):
            return 500

    monkeypatch.setattr(pycolmap, "extract_features", lambda *a, **k: None)
    monkeypatch.setattr(pycolmap, "match_exhaustive", lambda *a, **k: None)
    monkeypatch.setattr(pycolmap, "incremental_mapping", lambda *a, **k: {0: Rec()})


def test_sfm_rejects_an_implausible_focal(monkeypatch, tmp_path):
    _fake_colmap(monkeypatch, 20.0)  # f = 20 px on a 160 px wide frame: a 152 degree field of view
    with pytest.raises(RuntimeError, match="SfM failed: .*field of view"):
        video.run_sfm([np.zeros((48, 160, 3), np.uint8)] * 3, tmp_path, log=lambda *a: None)


def test_sfm_keeps_a_plausible_focal(monkeypatch, tmp_path):
    _fake_colmap(monkeypatch, 140.0)  # 59 degrees
    poses, K, *_ = video.run_sfm([np.zeros((48, 160, 3), np.uint8)] * 3, tmp_path, log=lambda *a: None)
    assert K[0, 0] == 140.0 and len(poses) == 1
