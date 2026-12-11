"""Per-region correction agent (orbis/agents/region_correction.py)."""

import numpy as np

from orbis.agents.region_correction import RegionCorrectingModels, correct_photo_depth_regions
from orbis.pipelines.core import Settings
from tests.test_correction_agent import _shot


def test_true_depth_is_left_alone():
    photo, r = _shot(0, soft=False)
    out, rep, cmap = correct_photo_depth_regions(photo, r, Settings(sky_dilate_px=0))
    assert out is r and rep["units"] == [] and not cmap.any()


def test_regions_are_tested_one_by_one_and_reported():
    photo, r = _shot(1)
    out, rep, cmap = correct_photo_depth_regions(photo, r, Settings(sky_dilate_px=0))
    assert rep["units"] and {u["kind"] for u in rep["units"]} <= {"plane", "edge"}
    for u in rep["units"]:
        assert u["kept"] == (u["gain_db"] is not None and u["gain_db"] >= 0.1 and u["probe_coverage_drop"] <= 0.01)
    if rep["chosen"].startswith("regions:"):
        name = rep["chosen"].split(":")[1]
        assert rep["checks"][name]["gain_db"] >= 0.3
        ok = r.valid & np.isfinite(r.depth)
        # unchanged pixels keep exactly the original depth
        same = ok & (cmap != 1)
        assert np.allclose(out.depth[same], r.depth[same], rtol=2e-4)
    assert cmap.shape == r.depth.shape


def test_wrapper_collects_reports_and_maps():
    photo, r = _shot(1)

    class Models:
        def get(self, task):
            return (lambda image, fov_x=None, resolution_level=7: r) if task == "geometry" else task

    rm = RegionCorrectingModels(Models(), Settings(sky_dilate_px=0))
    rm.get("geometry")(photo)
    assert rm.get("inpaint") == "inpaint"
    assert len(rm.reports) == 1 and len(rm.maps) == 1
