"""How generated (hole) depth is built from the geometry model's prediction.

Session-3 finding (STATUS 5d): re-running the geometry model on the stored images of the patched
run showed that its raw floor predictions faced up (0.64-0.89 of the new pixels) while the fused
floors did not (0.14-0.41). The residual towards the existing geometry was propagated across the
whole hole (harmonic fill with a ~100 px decay, plus the correction field's extrapolation), so a
twisted existing floor twisted every new floor that touched it. Hole depth now keeps the model's
own shape at the fitted scale and bends towards the existing geometry only near the seam.
"""

from types import SimpleNamespace

import numpy as np

from orbis.camera import Camera, yaw_pitch_pose
from orbis.geometry.align import harmonic_fill
from orbis.geometry.backproject import orientation_fractions, surface_normals
from orbis.pipelines import core
from orbis.world import World

UP = np.array([0.0, -1.0, 0.0])


def test_screened_fill_decays_with_distance_from_the_known_pixels():
    vals = np.zeros((8, 120))
    vals[:, 0] = 1.0
    known = np.zeros((8, 120), bool)
    known[:, 0] = True
    region = ~known
    far = harmonic_fill(vals, known, region)
    near = harmonic_fill(vals, known, region, decay_px=10)
    assert far[4, 20] > 0.7  # the old fill carries the boundary value deep into the hole
    assert abs(near[4, 20] - np.exp(-2.0)) < 0.03  # e^(-d/L) at d = 2L
    assert near[4, 60] < 0.01


def _down_cam(n=96):
    return Camera.from_fov(70.0, n, n).with_pose(yaw_pitch_pose([0, 0, 0], 0, -90))


def test_hole_depth_keeps_the_prediction_shape_away_from_the_seam(monkeypatch):
    """Existing floor twisted (log depth varies by 1.2 along y), prediction a level floor: the new
    floor meets the old one at the seam but is level far from it, and passes the orientation gate."""
    n = 96
    y, x = np.mgrid[0:n, 0:n]
    holes = x >= 55
    twist = 1.2 * (y / (n - 1) - 0.5)
    target = np.where(~holes, 1.6 * np.exp(twist), np.inf).astype(np.float32)
    rgb = np.full((n, n, 3), 0.5, np.float32)
    monkeypatch.setattr(core, "render_world", lambda *_: (rgb, target, ~holes, np.zeros_like(holes)))
    seen = []
    monkeypatch.setattr(core, "lift_view", lambda *a, **k: seen.append((a, k)) or SimpleNamespace(id=1, meta=k["meta"]))
    monkeypatch.setattr(core, "drop_superseded_layers", lambda *_: 0)
    pred = np.full((n, n), 1.6, np.float32)

    class Models:
        def get(self, task):
            return {"inpaint": lambda img, *a, **k: np.full_like(img, 180),
                    "geometry": lambda img, **k: SimpleNamespace(depth=pred, valid=np.ones((n, n), bool), normals=None)}[task]

    cam = _down_cam(n)
    r = core.expand_view(World(), cam, "room", Models(), core.Settings(color_harmonize=False), orient=(UP, 0.5))
    assert r.accepted, r.note
    (args, kw), = seen
    depth, valid = args[3], args[4]
    far = holes & (x >= 55 + 30) & valid
    f = orientation_fractions(surface_normals(depth, valid, cam), far, UP)
    assert f["up"] > 0.9, f
    # continuous at the seam: the first generated column meets the existing floor
    first = depth[:, 55] / target[:, 54]
    assert np.max(np.abs(np.log(first))) < 0.08
