"""Integration tests for world completion, with *oracle* models.

The inpainter and the geometry model are replaced by exact renders of a known synthetic
room, so these tests check the planner, fusion, layering and repair logic on their own,
not the quality of any learned model. They make no claim about generated content.
"""

import numpy as np

import orbis.pipelines.core as core
from benchmarks.synthetic import make_room
from orbis.camera import Camera, yaw_pitch_pose
from orbis.geometry.backproject import background_layer
from orbis.geometry.raster import render_mesh
from orbis.models.backends import GeometryResult
from orbis.pipelines.core import Settings, harmonize_colors, lift_view
from orbis.pipelines.generate import complete_world
from orbis.planner.scene_planner import ScenePlan, ScenePlanner
from orbis.qc.metrics import completeness, hole_fraction
from orbis.world import LABEL_LAYER, World


class OracleModels:
    def __init__(self, room):
        self.room, self.cam = room, None

    def _render(self, cam):
        rgb, d, m, _ = render_mesh(self.room.verts, self.room.faces, self.room.colors, cam)
        return (np.clip(rgb, 0, 1) * 255).astype(np.uint8), np.where(m, d, np.inf), m

    def get(self, task):
        return {"inpaint": self.inpaint, "geometry": self.geometry}[task]

    def inpaint(self, img, mask, prompt, negative=None, seed=0, steps=6):
        return self._render(self.cam)[0]

    def geometry(self, image, fov_x=None, resolution_level=7):
        _, d, m = self._render(self.cam)
        return GeometryResult(d, m, self.cam.K, None, True)


def _keyframe_world(room, s, W=128, H=96, fov=60.0):
    cam = Camera.from_fov(fov, W, H)
    models = OracleModels(room)
    rgb, d, m = models._render(cam)
    world = World({"mode": "test"})
    lift_view(world, rgb, cam, np.where(m, d, np.inf).astype(np.float32), m, None, "source", "room", s)
    return world, models


def test_background_layer_lies_behind_edges():
    d = np.full((40, 40), 4.0, np.float32)
    d[10:30, 10:30] = 2.0  # near square in front of a far wall
    rgb = np.zeros((40, 40, 3), np.uint8)
    rgb[d > 3] = (200, 50, 50)
    m, ld, lc = background_layer(d, rgb, np.ones_like(d, bool), rel_thresh=0.04, width=5)
    assert m.any() and not m[:10].any()  # only under the near square
    assert m[10:30, 10:15].all() and not m[15:25, 15:25].any()  # 5-px band inside the edge
    assert np.allclose(ld[m], 4.0, atol=0.05)  # continues the far wall depth
    assert lc[m][:, 0].mean() > 150  # with the far wall's colour


def test_background_layer_reduces_disocclusion_holes():
    room = make_room(seed=1)
    cams = Camera.from_fov(60.0, 128, 96)
    moved = cams.with_pose(yaw_pitch_pose([0.35, 0.0, 0.2], 0, 0))
    res = {}
    for px in (0, 24):
        s = Settings(bg_layer_px=px, sky_dilate_px=0)
        world, _ = _keyframe_world(room, s)
        res[px] = hole_fraction(world, moved.with_pose(moved.c2w), res=128, open_px=0)
    assert res[24] < res[0]


def test_harmonize_colors_removes_exposure_seam():
    ref = np.full((64, 64, 3), 120, np.uint8)
    gen = np.full((64, 64, 3), 150, np.uint8)  # inpainter drifted +30 everywhere
    region = np.zeros((64, 64), bool)
    region[16:48, 16:48] = True
    out, info = harmonize_colors(gen, ref, region, ~region)
    assert info["color_seam_before"] > 25
    edge = region & ~np.pad(np.ones((24, 24), bool), 20)[:64, :64]
    assert abs(float(out[edge].mean()) - 120) < 6


def test_coverage_schedule_is_balanced_and_complete():
    sched = ScenePlanner.coverage_schedule("interior", 70.0, 70.0)
    ring = [y for ph, k, y, p in sched if ph == "ring"]
    assert ring[0] == 0 and ring[1] > 0 and ring[2] < 0  # alternates right/left from the keyframe
    assert max(ring) >= 150 and min(ring) <= -110  # reaches the back of the room
    pitches = {p for _, _, _, p in sched}
    assert -90 in pitches and 90 in pitches


def test_complete_world_with_oracle_reaches_full_coverage(monkeypatch):
    room = make_room(seed=2)
    s = Settings(expand_fov_min=70.0)
    world, models = _keyframe_world(room, s)
    before = completeness(world, res=96)["coverage_mean"]
    orig = core.render_world

    def spy(w, cam):
        models.cam = cam
        return orig(w, cam)

    monkeypatch.setattr(core, "render_world", spy)
    plan = ScenePlan(prompt="room", scene_type="interior", seed=0)
    recs = complete_world(world, plan, models, s, max_steps=40, walk_steps=2, repair_steps=3, log=lambda *a: None)
    after = completeness(world, res=96)
    assert before < 0.6
    assert after["coverage_mean"] > 0.97, after["worst"]
    assert all(r["accepted"] for r in recs if r["note"] == "")
    assert (world.gaussians.label == LABEL_LAYER).any()
