"""Model-free regression tests for the expansion gate and deferred directions."""

from types import SimpleNamespace

import numpy as np
import pytest

from orbis.camera import Camera
from orbis.geometry.gaussians import GaussianCloud
from orbis.pipelines import core, generate
from orbis.planner.scene_planner import ScenePlan, ScenePlanner
from orbis.qc import metrics
from orbis.world import World


def _depths():
    y, x = np.mgrid[:96, :96]
    holes = x >= 55
    target = np.where(~holes, 3.0, np.inf).astype(np.float32)
    return y, holes, target


def test_spatial_field_recovers_smooth_seam_error_without_training_on_seam(monkeypatch):
    y, holes, target = _depths()
    pred = (3.0 * np.exp(-0.45 * (2 * y / 95 - 1))).astype(np.float32)
    original = core.smooth_correction_field

    def check_training(shape, uv, residual, **kwargs):
        # Columns 53 and 54 are the two-pixel validation band. Neither they
        # nor any unknown pixel may be used to fit the field.
        assert (uv[:, 0] < 53).all()
        return original(shape, uv, residual, **kwargs)

    monkeypatch.setattr(core, "smooth_correction_field", check_training)
    aligned, info, seam = core.align_expansion_depth(pred, target, ~holes, holes, 0.15)
    assert info["ok"] and info["field_used"]
    assert info["seam_raw"] > 0.15
    assert seam < 0.05 and info["seam_p90"] < 0.10
    assert np.allclose(aligned[:, 53:55], 3.0, rtol=0.12)
    # Good predictions keep the original scale-only path.
    _, clean, err = core.align_expansion_depth(np.full_like(pred, 1.5), target, ~holes, holes, 0.15)
    assert clean["ok"] and not clean["field_used"] and err < 1e-5


def test_missing_valid_seam_is_not_perfect_alignment():
    _, holes, target = _depths()
    pred = np.full_like(target, 3.0)
    pred[:, 53:55] = np.inf  # plentiful fit support, but no valid seam samples
    _, info, seam = core.align_expansion_depth(pred, target, ~holes, holes, 0.15)
    assert not info["ok"] and info["seam_samples"] == 0
    assert np.isinf(seam)


def _stub_view(monkeypatch, seam_factor):
    _, holes, target = _depths()
    pred = np.full_like(target, 3.0)
    pred[:, 53:55] *= seam_factor  # abrupt error confined to the held-out band
    rgb = np.full((*holes.shape, 3), 0.4, np.float32)
    monkeypatch.setattr(core, "render_world", lambda *_: (rgb, target, ~holes, np.zeros_like(holes)))
    cam = Camera.from_fov(70.0, 96, 96)

    class Models:
        def get(self, task):
            return {"inpaint": self.inpaint, "geometry": self.geometry}[task]

        def inpaint(self, img, mask, prompt, **kwargs):
            return np.full_like(img, 220)

        def geometry(self, img, **kwargs):
            assert np.array_equal(img[~holes], (rgb[~holes] * 255).astype(np.uint8))
            return SimpleNamespace(depth=pred, valid=np.ones_like(holes), normals=None)

    return cam, Models()


def test_rejected_expansion_does_not_fuse_or_delete_layers(monkeypatch):
    cam, models = _stub_view(monkeypatch, seam_factor=2.0)
    world = World({"layer_pixels": 7})
    world.gaussians = GaussianCloud(means=np.array([[1, 2, 3]], np.float32))
    world.memory = object()
    before = (world.gaussians, world.mesh, world.memory, world.views, dict(world.meta))

    def forbidden(*args, **kwargs):
        pytest.fail("a rejected expansion must not mutate world geometry or memory")

    monkeypatch.setattr(core, "lift_view", forbidden)
    monkeypatch.setattr(core, "drop_superseded_layers", forbidden)
    result = core.expand_view(world, cam, "room", models, core.Settings(color_harmonize=False), allow_soft=True)
    assert not result.accepted and result.view is None and not result.skipped
    assert result.seam_rel_err > 0.30
    assert all(a is b for a, b in zip(before[:4], (world.gaussians, world.mesh, world.memory, world.views)))
    assert world.meta == before[4]


def test_soft_accept_is_explicit_and_only_when_allowed(monkeypatch):
    cam, models = _stub_view(monkeypatch, seam_factor=1.22)
    world = World()
    seen = []

    def lift(*args, **kwargs):
        seen.append(kwargs["meta"])
        return SimpleNamespace(id=1, meta=kwargs["meta"])

    monkeypatch.setattr(core, "lift_view", lift)
    monkeypatch.setattr(core, "drop_superseded_layers", lambda *_: 0)
    s = core.Settings(color_harmonize=False)
    strict = core.expand_view(world, cam, "room", models, s)
    assert not strict.accepted and not seen
    soft = core.expand_view(world, cam, "room", models, s, allow_soft=True)
    assert soft.accepted and soft.soft_accept and len(seen) == 1
    assert 0.15 < soft.seam_rel_err <= 0.30
    assert seen[0]["soft_accept"]


def test_retry_alignment_failure_but_stop_on_skip(monkeypatch):
    calls = []
    answers = [core.ExpandResult(None, 0.4, {}, float("inf"), False, 0.0, "alignment failed"),
               core.ExpandResult(None, 0.0, {}, 0.0, False, 0.0, "nothing to reveal", skipped=True)]

    def expand(*args, **kwargs):
        calls.append(kwargs["allow_soft"])
        return answers.pop(0)

    monkeypatch.setattr(generate, "expand_view", expand)
    records = []
    assert generate._attempt(World(), "key", None, "room", "", None, core.Settings(), 7, 2,
                             records, lambda *_: None, None)
    assert calls == [False, False]
    assert len(records) == 2 and records[1]["skipped"] and not records[0]["skipped"]


@pytest.mark.parametrize("recover", [True, False])
def test_failed_direction_revisited_once_after_commit(monkeypatch, recover):
    world = World()
    cam = Camera.from_fov(70, 96, 96)
    world.views = [SimpleNamespace(camera=cam)]
    schedule = [("ceiling", "yaw0_pitch90", 0, 90), ("ring", "yaw-36_pitch0", -36, 0),
                ("ring", "yaw36_pitch0", 36, 0)]
    monkeypatch.setattr(ScenePlanner, "coverage_schedule", staticmethod(lambda *_: schedule))
    monkeypatch.setattr(metrics, "hole_fraction", lambda w, c, **kw: 0.95 if c.forward[1] < -0.9 else 0.4)
    monkeypatch.setattr(metrics, "scene_scale", lambda *_: 1.0)
    calls = []

    def attempt(w, key, *args, **kwargs):
        calls.append(key)
        ok = key == "yaw36_pitch0" or (recover and calls.count(key) == 2)
        if ok:
            w.views.append(SimpleNamespace(camera=cam))
        return ok

    monkeypatch.setattr(generate, "_attempt", attempt)
    generate.complete_world(world, ScenePlan("room", "interior"), None, core.Settings(), max_steps=3,
                            walk_steps=0, repair_steps=0, log=lambda *_: None)
    assert calls == ["yaw-36_pitch0", "yaw36_pitch0", "yaw-36_pitch0"]
    assert set(world.meta["used_view_keys"]) == ({"yaw36_pitch0", "yaw-36_pitch0"} if recover else {"yaw36_pitch0"})
    assert world.meta["completion"]["steps"] == 3
    assert "yaw0_pitch90" in world.meta["completion"]["unresolved_sphere_keys"]
    assert ("yaw-36_pitch0" in world.meta["completion"]["unresolved_sphere_keys"]) == (not recover)


def test_old_failed_keys_become_eligible_on_resume():
    world = World({"used_view_keys": ["failed", "accepted", "covered", "legacy"], "expansion": [
        {"view_key": "failed", "accepted": False},
        {"view_key": "accepted", "accepted": False},
        {"view_key": "accepted", "accepted": True},
        {"view_key": "covered", "accepted": False, "note": "nothing to reveal"},
    ]})
    assert generate._used_view_keys(world) == {"accepted", "covered", "legacy"}


def test_qc_counts_alignment_failures_but_not_skips():
    world = World({"expansion": [
        {"accepted": False, "note": "alignment failed", "skipped": False},
        {"accepted": False, "note": "nothing to reveal"},
        {"accepted": False, "skipped": True},
    ]})
    assert metrics.consistency(world)["rejected_attempts"] == 1
    world.meta["expansion"].append({"accepted": True, "soft_accept": True, "seam_rel_err": 0.22})
    qc = metrics.consistency(world)
    assert qc["soft_accepted_steps"] == 1 and qc["seam_rel_err_max"] == 0.22
    assert qc["rejected_attempts"] == 1
