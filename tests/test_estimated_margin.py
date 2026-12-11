"""Estimated surroundings around a single photo are added, labelled and counted (Duet)."""

import numpy as np

from orbis.camera import Camera
from orbis.geometry.estimated_margin import estimate_margin
from orbis.pipelines.core import Settings, lift_view
from orbis.world import LABEL_LAYER, World


def _room(H=60, W=80):
    cam = Camera.from_fov(60.0, W, H)
    d = np.full((H, W), 3.0, np.float32) + np.linspace(0, 1, W, dtype=np.float32)[None]
    img = np.zeros((H, W, 3), np.uint8)
    img[..., 0] = np.linspace(0, 255, W, dtype=np.uint8)[None]
    img[..., 1] = 120
    return cam, d, img, None


def test_margin_canvas_marks_only_outside_as_estimated():
    cam, d, img, _ = _room()
    Kb, db, rgb, est = estimate_margin(img, d, np.ones_like(d, bool), cam.K, frac=0.25)
    m = (db.shape[1] - d.shape[1]) // 2
    assert db.shape == (d.shape[0] + 2 * m, d.shape[1] + 2 * m)
    assert not est[m:-m, m:-m].any() and est[:m].all()
    assert np.isfinite(db[est]).all() and (db[est] > 0).all()
    assert np.array_equal(rgb[m:-m, m:-m], img)


def test_lift_view_adds_labelled_estimated_faces_only_when_enabled():
    cam, d, img, _ = _room()
    off = World({})
    lift_view(off, img, cam, d, np.ones_like(d, bool), None, "photo", "", Settings(estimated_margin=0.0, bg_layer_px=0))
    on = World({})
    lift_view(on, img, cam, d, np.ones_like(d, bool), None, "photo", "", Settings(estimated_margin=0.25, bg_layer_px=0))
    assert "estimated" not in off.meta
    added = on.mesh.n_faces - off.mesh.n_faces
    assert added > 0 and on.meta["estimated"]["margin_faces"] == added
    assert int((on.mesh.face_label == LABEL_LAYER).sum()) == added
