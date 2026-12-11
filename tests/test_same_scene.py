"""Fast camera moves are not scene cuts (orbis.pipelines.video_prep.same_scene), found on real TUM RGB-D video."""
import numpy as np

from benchmarks.video_scenarios import build
from orbis.pipelines import video_prep as vp


def _grey(f):
    return vp._grey(vp._small(f)[0])


def test_same_place_far_apart_frames_match_and_other_room_does_not():
    clean = build("clean", n=24)
    ok, disp = vp.same_scene(_grey(clean.frames[4]), _grey(clean.frames[6]))
    assert ok and disp > 1.0
    cut = build("cut", n=24)
    k = cut.notes["cut_index"]
    ok, _ = vp.same_scene(_grey(cut.frames[k - 1]), _grey(cut.frames[k]))
    assert not ok


def test_low_track_survival_alone_no_longer_splits_one_place(monkeypatch):
    clean = build("clean", n=24)
    # simulate Lucas-Kanade losing most tracks on every step, as on fast hand-held footage
    real = vp.track_motion
    monkeypatch.setattr(vp, "track_motion", lambda a, b, ign=None: (0.1, real(a, b, ign)[1]))
    sel = vp.select_keyframes(clean.frames, 24)
    assert len(sel.segments) == 1
    # with the geometric check switched off, the same clip would be cut into pieces
    monkeypatch.setattr(vp, "same_scene", lambda *a, **k: (False, float("nan")))
    assert len(vp.select_keyframes(clean.frames, 24).segments) > 1
