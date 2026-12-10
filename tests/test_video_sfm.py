"""The SfM front end of video_to_world: which COLMAP model is used, and how it fails."""

import numpy as np
import pycolmap
import pytest

from orbis.pipelines.video import pick_sfm_model, run_sfm


class _FakeModel:
    def __init__(self, n_images, n_points):
        self._images, self._points = n_images, n_points

    def num_reg_images(self):
        return self._images

    def num_points3D(self):
        return self._points


def test_a_model_without_3d_points_is_a_clear_failure(monkeypatch, tmp_path):
    # pure camera rotation: COLMAP registered 5 frames but kept no 3D points (seen in the V1 baseline)
    for name in ("extract_features", "match_exhaustive", "match_sequential"):
        monkeypatch.setattr(pycolmap, name, lambda *a, **k: None)
    monkeypatch.setattr(pycolmap, "incremental_mapping", lambda *a, **k: {0: _FakeModel(5, 0)})
    with pytest.raises(RuntimeError, match="3D points"):
        run_sfm([np.zeros((8, 8, 3), np.uint8)] * 4, tmp_path, log=lambda *a: None)


def test_the_largest_model_with_3d_points_is_used():
    pointless, small, large = _FakeModel(20, 0), _FakeModel(5, 400), _FakeModel(12, 375)
    assert pick_sfm_model({0: pointless, 1: small, 2: large}) is large


def test_no_usable_model_names_both_counts():
    with pytest.raises(RuntimeError, match="5 frames.*0 3D points"):
        pick_sfm_model({0: _FakeModel(5, 0), 1: _FakeModel(1, 30)})
