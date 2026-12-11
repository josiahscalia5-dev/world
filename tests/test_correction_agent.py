"""Image-world correction agent (orbis.agents.image_correction): it inspects, tries, verifies and reverts."""

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("numba")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.image_accuracy import FOV, H, SHOTS, W, render_truth, soften  # noqa: E402
from benchmarks.synthetic import make_room  # noqa: E402
from orbis.agents.image_correction import AgentConfig, CorrectingModels, correct_photo_depth  # noqa: E402
from orbis.camera import Camera, look_at  # noqa: E402
from orbis.models.backends import GeometryResult  # noqa: E402
from orbis.pipelines.core import Settings, image_to_world_view  # noqa: E402
from orbis.world import World  # noqa: E402


def _shot(i=2, soft=True):
    seed, eye, target = SHOTS[i]
    room = make_room(seed=seed)
    cam = Camera.from_fov(FOV, W, H, look_at(eye, target))
    photo, d, m = render_truth(room, cam)
    if soft:
        d = soften(d, m, seed)
    return photo, GeometryResult(d, m, cam.K, None, True)


def test_report_lists_every_candidate_with_its_checks():
    photo, r = _shot(2)
    out, rep = correct_photo_depth(photo, r, Settings(sky_dilate_px=0))
    assert set(rep["candidates"]) == {"snap", "flatten", "snap+flatten"}
    for c in rep["candidates"].values():
        assert {"source_gain_db", "probe_coverage_drop"} <= set(c["checks"])
    assert rep["chosen"] in ("none", "snap", "flatten", "snap+flatten") and rep["reason"]
    if rep["chosen"] == "none":
        assert out is r
    else:
        c = rep["candidates"][rep["chosen"]]
        assert c["accepted"] and c["checks"]["source_gain_db"] >= AgentConfig().min_source_gain_db
        assert not np.array_equal(out.depth, r.depth)


def test_a_correction_that_does_not_verify_is_reverted():
    photo, r = _shot(2)
    out, rep = correct_photo_depth(photo, r, Settings(sky_dilate_px=0), AgentConfig(min_source_gain_db=99.0))
    assert rep["chosen"] == "none" and out is r
    assert not any(c["accepted"] for c in rep["candidates"].values())


def test_true_depth_is_not_made_worse():
    photo, r = _shot(0, soft=False)
    out, rep = correct_photo_depth(photo, r, Settings(sky_dilate_px=0))
    # clean depth is recognised before any correction is tried, and left exactly as it was
    assert rep["findings"]["plane_noise_rel"] < 0.006
    assert rep["plan"] == [] and rep["chosen"] == "none"
    assert out is r


def test_noisy_depth_still_gets_candidates_tried():
    photo, r = _shot(0)
    _, rep = correct_photo_depth(photo, r, Settings(sky_dilate_px=0))
    assert rep["findings"]["plane_noise_rel"] >= 0.006
    assert set(rep["candidates"]) == {"snap", "flatten", "snap+flatten"}


def test_correcting_models_wraps_only_the_geometry_model():
    photo, r = _shot(1)

    class Models:
        def get(self, task):
            if task == "geometry":
                return lambda image, fov_x=None, resolution_level=7: r
            return "other-" + task

    cm = CorrectingModels(Models(), Settings(sky_dilate_px=0))
    assert cm.get("inpaint") == "other-inpaint"
    w = World({"mode": "test"})
    v = image_to_world_view(w, photo, cm, Settings(sky_dilate_px=0))
    assert len(cm.reports) == 1 and cm.reports[0]["agent"] == "image_correction"
    assert w.mesh.n_faces > 0 and v.depth.shape == r.depth.shape
