"""Follow-ups to the owner-supplied seam patch (tests/test_expansion_seams.py): callers and
cases the patch did not cover. Model-free: renders and models are stubs."""

from types import SimpleNamespace

import numpy as np

from orbis.camera import Camera
from orbis.pipelines import core, edit, generate
from orbis.qc import metrics
from orbis.world import World


def _sky_bordered():
    """Holes on the right (x >= 55) bordered only by sky (40 <= x < 55); real geometry at x < 40."""
    y, x = np.mgrid[:96, :96]
    holes = x >= 55
    sky = ~holes & (x >= 40)
    target = np.where(x < 40, 3.0, np.inf).astype(np.float32)
    return holes, sky, target


def test_holes_bordered_only_by_sky_have_no_geometric_seam_to_check():
    # An exterior view looking up: the new region touches only the sky dome. There is no depth
    # seam to validate, so this is not an alignment failure (the pre-patch code accepted it).
    holes, sky, target = _sky_bordered()
    pred = np.full(holes.shape, 1.5, np.float32)  # consistent geometry at half the scale
    known = ~holes & ~sky
    aligned, info, seam = core.align_expansion_depth(pred, target, known, holes, 0.15)
    assert info["ok"] and info["seam_vacuous"] and info["seam_eligible"] == 0
    assert seam == 0.0
    assert np.allclose(aligned[known], 3.0, rtol=1e-4)  # the scale is still fitted on real geometry


def test_sky_bordered_expansion_is_accepted_and_flagged(monkeypatch):
    holes, sky, target = _sky_bordered()
    rgb = np.full((*holes.shape, 3), 0.5, np.float32)
    monkeypatch.setattr(core, "render_world", lambda *_: (rgb, target, ~holes, sky))
    seen = []
    monkeypatch.setattr(core, "lift_view", lambda *a, **k: seen.append(k["meta"]) or SimpleNamespace(id=1, meta=k["meta"]))
    monkeypatch.setattr(core, "drop_superseded_layers", lambda *_: 0)

    class Models:
        def get(self, task):
            return {"inpaint": lambda img, *a, **k: np.full_like(img, 200),
                    "geometry": lambda img, **k: SimpleNamespace(depth=np.full(holes.shape, 1.5, np.float32),
                                                                 valid=~sky, normals=None)}[task]

    r = core.expand_view(World(), Camera.from_fov(70.0, 96, 96), "street", Models(), core.Settings(color_harmonize=False))
    assert r.accepted and not r.soft_accept and r.view is not None
    assert seen and seen[0]["align"]["seam_vacuous"]


def test_a_real_seam_without_valid_predictions_still_fails():
    # Geometry borders the hole but the prediction is invalid there: a genuine conflict.
    y, x = np.mgrid[:96, :96]
    holes = x >= 55
    target = np.where(~holes, 3.0, np.inf).astype(np.float32)
    pred = np.full(holes.shape, 3.0, np.float32)
    pred[:, 50:55] = np.inf
    _, info, seam = core.align_expansion_depth(pred, target, ~holes, holes, 0.15)
    assert not info["ok"] and not info.get("seam_vacuous") and np.isinf(seam)


def test_consistency_excludes_vacuous_seams_from_seam_statistics():
    world = World({"expansion": [
        {"accepted": True, "seam_rel_err": 0.0, "seam_vacuous": True},
        {"accepted": True, "seam_rel_err": 0.1},
        {"accepted": True, "seam_rel_err": 0.12},
    ]})
    qc = metrics.consistency(world)
    assert qc["seam_vacuous_steps"] == 1
    assert qc["seam_rel_err_median"] == 0.11 and qc["seam_rel_err_max"] == 0.12


def _edit_world():
    world = World({"prompt": "room"})
    cam = Camera.from_fov(60.0, 32, 24)
    world.views = [SimpleNamespace(id=0, camera=cam, kind="source")]
    from orbis.geometry.gaussians import GaussianCloud
    n = 60
    world.gaussians = GaussianCloud(means=np.tile(np.array([[0.0, 0.0, 2.0]], np.float32), (n, 1)),
                                    scales=np.full((n, 3), 0.01, np.float32), quats=np.tile([1.0, 0, 0, 0], (n, 1)).astype(np.float32),
                                    opacities=np.ones(n, np.float32), colors=np.full((n, 3), 0.5, np.float32),
                                    view_id=np.zeros(n, np.int32), pix=np.arange(n), label=np.full(n, -1, np.int16))
    return world


def test_regenerate_edit_retries_and_soft_accepts_on_the_last_attempt(monkeypatch):
    # The patch made expand_view reject (and not fuse) any seam above 0.15 unless the caller
    # allows a soft accept. Before it, regenerate always fused the new content. The edit now
    # uses the same retry policy as world building: new seeds, soft accept only on the last try.
    calls = []

    def expand(world, cam, prompt, models, s, seed=0, min_hole_frac=0.01, hint="", allow_soft=False, orient=None):
        calls.append((seed, allow_soft))
        if allow_soft:
            return core.ExpandResult(SimpleNamespace(id=1, meta={}), 0.2, {}, 0.22, True, 0.0, soft_accept=True)
        return core.ExpandResult(None, 0.2, {}, 0.22, False, 0.0)

    monkeypatch.setattr(generate, "expand_view", expand)
    rep = edit.apply_edit(_edit_world(), None, core.Settings(), box=[-1, -1, 1, 1, 1, 3], op="regenerate", seed=5)
    assert calls == [(5, False), (6, False), (7, True)]
    assert rep["regenerate"]["accepted"] and rep["regenerate"]["soft_accept"]
    assert rep["regenerate"]["attempts"] == 3


def test_regenerate_edit_reports_an_unresolved_hole(monkeypatch):
    monkeypatch.setattr(generate, "expand_view",
                        lambda *a, **k: core.ExpandResult(None, 0.2, {}, 0.5, False, 0.0))
    rep = edit.apply_edit(_edit_world(), None, core.Settings(), box=[-1, -1, 1, 1, 1, 3], op="regenerate")
    assert not rep["regenerate"]["accepted"] and rep["regenerate"]["attempts"] == 3
    assert rep["removed_gaussians"] == 60  # the removal itself still happened and is reported


def _field_scene(monkeypatch, pred, **settings):
    y, x = np.mgrid[:96, :96]
    holes = x >= 55
    target = np.where(~holes, 3.0, np.inf).astype(np.float32)
    rgb = np.full((*holes.shape, 3), 0.4, np.float32)
    monkeypatch.setattr(core, "render_world", lambda *_: (rgb, target, ~holes, np.zeros_like(holes)))
    seen = []
    monkeypatch.setattr(core, "lift_view", lambda *a, **k: seen.append((a, k)) or SimpleNamespace(id=1, meta=k["meta"]))
    monkeypatch.setattr(core, "drop_superseded_layers", lambda *_: 0)

    class Models:
        def get(self, task):
            return {"inpaint": lambda img, *a, **k: np.full_like(img, 220),
                    "geometry": lambda img, **k: SimpleNamespace(depth=pred, valid=np.ones_like(holes), normals=None)}[task]

    r = core.expand_view(World(), Camera.from_fov(70.0, 96, 96), "room", Models(),
                         core.Settings(color_harmonize=False, **settings))
    return r, seen, holes


def test_the_field_decides_the_gate_but_does_not_shape_hole_depth(monkeypatch):
    # Before the session-3 fix, a field-corrected view continued the field's trend across the
    # hole (up to 0.37 in log depth beyond the residual fill in the patched run, which only the
    # 2-px seam band had validated). Now hole depth is the prediction at the fitted scale, bent
    # towards the existing geometry only near the seam, and every view reports that bend.
    y, x = np.mgrid[:96, :96]
    tilt = (3.0 * np.exp(-0.015 * (x - 30))).astype(np.float32)  # MoGe tilted against the world
    r, seen, holes = _field_scene(monkeypatch, tilt, seam_blend_px=8.0)
    assert r.accepted and r.align["field_used"]
    depth = seen[0][0][3]
    far = holes & (x >= 55 + 24)  # three blend lengths from the seam
    assert np.abs(np.log(depth[far] / (tilt[far] * r.align["scale"]))).max() < 0.03
    meta = seen[0][1]["meta"]["align"]
    assert 0.0 < meta["hole_bend_p95"] < 1.0
    # A prediction that already agrees with the world needs (almost) no bend.
    r2, seen2, _ = _field_scene(monkeypatch, np.full(holes.shape, 1.5, np.float32))
    assert r2.accepted and not r2.align["field_used"] and seen2[0][1]["meta"]["align"]["hole_bend_p95"] < 1e-3
