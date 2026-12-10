"""Floor and ceiling views must not be prompted with wall content. With the full room prompt
("... sofa, wooden floor and large windows") the inpainter painted whole rooms, windows included,
into the floor (STATUS 5.5 visual inspection; views 7-11 and the nadir)."""

from types import SimpleNamespace

import numpy as np

from orbis.camera import Camera
from orbis.pipelines import core, generate
from orbis.planner.scene_planner import STYLE_SUFFIX, ScenePlan, ScenePlanner
from orbis.qc import metrics
from orbis.world import World

LIVING = "a cozy scandinavian living room with a sofa, wooden floor and large windows"


def test_floor_prompt_keeps_floor_terms_and_drops_wall_content():
    p = ScenePlanner.direction_prompt(LIVING, "interior", -38)
    assert "wooden floor" in p and "floor of a cozy scandinavian living room" in p
    assert "window" not in p and "sofa" not in p
    assert p.endswith(STYLE_SUFFIX)


def test_ceiling_prompt_has_no_floor_or_wall_content():
    p = ScenePlanner.direction_prompt(LIVING, "interior", 90)
    assert "ceiling" in p and "window" not in p and "sofa" not in p and "wooden floor" not in p
    p2 = ScenePlanner.direction_prompt("a loft with exposed wooden beams, a rug and brick walls", "interior", 40)
    assert "exposed wooden beams" in p2 and "rug" not in p2 and "brick" not in p2


def test_horizontal_views_keep_the_full_prompt():
    assert ScenePlanner.direction_prompt(LIVING, "interior", 0) is None
    assert ScenePlanner.direction_prompt(LIVING, "interior", -25) is None  # walk-in views


def test_exterior_and_plain_prompts():
    g = ScenePlanner.direction_prompt("a misty pine forest with a mossy path and tall trees", "exterior", -40)
    assert "mossy path" in g and "ground of a misty pine forest" in g and "tall trees" not in g
    s = ScenePlanner.direction_prompt("a misty pine forest with a mossy path and tall trees", "exterior", 90)
    assert "sky above a misty pine forest" in s and "path" not in s
    c = ScenePlanner.direction_prompt("a dark gothic cathedral", "interior", -90)
    assert "the floor" in c and "floor of a dark gothic cathedral" in c


def test_complete_world_prompts_by_camera_pitch(monkeypatch):
    world = World()
    cam = Camera.from_fov(70, 96, 96)
    world.views = [SimpleNamespace(camera=cam)]
    schedule = [("ring", "yaw36_pitch0", 36, 0), ("floor", "yaw0_pitch-38", 0, -38),
                ("floor", "yaw0_pitch-90", 0, -90), ("ceiling", "yaw0_pitch38", 0, 38)]
    monkeypatch.setattr(ScenePlanner, "coverage_schedule", staticmethod(lambda *_: schedule))
    monkeypatch.setattr(metrics, "hole_fraction", lambda *a, **k: 0.4)
    monkeypatch.setattr(metrics, "scene_scale", lambda *_: 1.0)
    seen = {}

    def attempt(w, key, c, prompt, hint, *args, **kwargs):
        seen[key] = (prompt, hint)
        return True

    monkeypatch.setattr(generate, "_attempt", attempt)
    plan = ScenePlan(LIVING, "interior", keyframe_prompt=f"{LIVING}, {STYLE_SUFFIX}")
    generate.complete_world(world, plan, None, core.Settings(), max_steps=4, walk_steps=0, repair_steps=0,
                            log=lambda *_: None)
    assert seen["yaw36_pitch0"] == (plan.keyframe_prompt, "")
    for key in ("yaw0_pitch-38", "yaw0_pitch-90"):
        prompt, hint = seen[key]
        assert "window" not in prompt and "wooden floor" in prompt and hint == ""
    assert "window" not in seen["yaw0_pitch38"][0] and "ceiling" in seen["yaw0_pitch38"][0]
    assert world.meta["expansion_prompts"]["floor"] == seen["yaw0_pitch-38"][0]
