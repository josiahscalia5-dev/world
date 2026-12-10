"""Orientation plausibility of steep views: generated floor geometry must face up, ceiling geometry
down. Calibrated on the session-3 pre-patch world (STATUS 5.5): floor views that painted rooms or
windows into the floor had 0.10-0.38 of their new geometry facing up, good ones 0.50-0.69; the
nadir 0.23 and the zenith repair view 0.09 (facing down)."""

from types import SimpleNamespace

import numpy as np

from orbis.camera import Camera, yaw_pitch_pose
from orbis.geometry.backproject import orientation_fractions, surface_normals
from orbis.pipelines import core, generate
from orbis.planner.scene_planner import ScenePlan, ScenePlanner
from orbis.qc import metrics
from orbis.world import World

UP = np.array([0.0, -1.0, 0.0])  # OpenCV world of a level keyframe camera: y points down


def _down_cam(n=96):
    return Camera.from_fov(70.0, n, n).with_pose(yaw_pitch_pose([0, 0, 0], 0, -90))


def test_floor_plane_faces_up_and_a_steep_ramp_does_not():
    cam = _down_cam()
    valid = np.ones((96, 96), bool)
    floor = np.full((96, 96), 1.6, np.float32)  # straight down at a level floor: constant z-depth
    f = orientation_fractions(surface_normals(floor, valid, cam), valid, UP)
    assert f["up"] > 0.95 and f["down"] == 0.0
    x = np.arange(96)[None, :].repeat(96, 0)
    ramp = (1.6 * np.exp(0.08 * x)).astype(np.float32)  # surface nearly along the optical axis: a wall
    f2 = orientation_fractions(surface_normals(ramp, valid, cam), valid, UP)
    assert f2["up"] < 0.05 and f2["valid"] > 0.9


def _floor_scene(monkeypatch, hole_depth):
    x = np.arange(96)[None, :].repeat(96, 0)
    holes = x >= 55
    target = np.where(~holes, 1.6, np.inf).astype(np.float32)
    rgb = np.full((96, 96, 3), 0.5, np.float32)
    monkeypatch.setattr(core, "render_world", lambda *_: (rgb, target, ~holes, np.zeros_like(holes)))
    seen = []
    monkeypatch.setattr(core, "lift_view", lambda *a, **k: seen.append(k["meta"]) or SimpleNamespace(id=1, meta=k["meta"]))
    monkeypatch.setattr(core, "drop_superseded_layers", lambda *_: 0)
    pred = np.where(holes, hole_depth, 1.6).astype(np.float32)

    class Models:
        def get(self, task):
            return {"inpaint": lambda img, *a, **k: np.full_like(img, 180),
                    "geometry": lambda img, **k: SimpleNamespace(depth=pred, valid=np.ones_like(holes), normals=None)}[task]

    r = core.expand_view(World(), _down_cam(), "room", Models(), core.Settings(color_harmonize=False),
                         orient=(UP, 0.5))
    return r, seen


def test_a_wall_generated_into_the_floor_is_rejected_before_fusion(monkeypatch):
    x = np.arange(96)[None, :].repeat(96, 0)
    r, seen = _floor_scene(monkeypatch, 1.6 * np.exp(0.08 * (x - 54)))
    assert not r.accepted and r.view is None and not seen
    assert "implausible orientation" in r.note and r.align["orient_frac"] < 0.5


def test_a_generated_floor_is_accepted_and_reports_its_orientation(monkeypatch):
    r, seen = _floor_scene(monkeypatch, 1.6)
    assert r.accepted and seen and seen[0]["align"]["orient_frac"] > 0.95


def test_complete_world_requests_orientation_only_for_steep_views(monkeypatch):
    world = World()
    cam = Camera.from_fov(70, 96, 96)
    world.views = [SimpleNamespace(camera=cam)]
    schedule = [("ring", "yaw36_pitch0", 36, 0), ("floor", "yaw0_pitch-38", 0, -38),
                ("floor", "yaw0_pitch-90", 0, -90), ("ceiling", "yaw0_pitch38", 0, 38)]
    monkeypatch.setattr(ScenePlanner, "coverage_schedule", staticmethod(lambda *_: schedule))
    monkeypatch.setattr(metrics, "hole_fraction", lambda *a, **k: 0.4)
    monkeypatch.setattr(metrics, "scene_scale", lambda *_: 1.0)
    seen = {}
    monkeypatch.setattr(generate, "_attempt", lambda w, key, *a, **k: seen.setdefault(key, k.get("orient")) or True)
    s = core.Settings()
    generate.complete_world(world, ScenePlan("a room", "interior"), None, s, max_steps=4, walk_steps=0,
                            repair_steps=0, log=lambda *_: None)
    assert seen["yaw36_pitch0"] is None
    e, m = seen["yaw0_pitch-38"]
    assert np.allclose(e, UP, atol=1e-6) and m == s.orient_min["floor"]
    assert seen["yaw0_pitch-90"][1] == s.orient_min["pole"]
    e, m = seen["yaw0_pitch38"]
    assert np.allclose(e, -UP, atol=1e-6) and m == s.orient_min["ceiling"]


def test_qc_reports_orientation_of_steep_views():
    world = World()
    base = Camera.from_fov(70.0, 96, 96)
    core.lift_view(world, np.full((96, 96, 3), 128, np.uint8), base, np.full((96, 96), 3.0, np.float32),
                   np.ones((96, 96), bool), None, "source", "", core.Settings())
    core.lift_view(world, np.full((96, 96, 3), 90, np.uint8), _down_cam(), np.full((96, 96), 1.6, np.float32),
                   np.ones((96, 96), bool), None, "generated", "", core.Settings())
    o = metrics.orientation_plausibility(world)
    assert o["n_views"] == 1 and o["views"][0]["surface"] == "floor" and o["views"][0]["frac"] > 0.95
    assert o["below_threshold"] == 0
