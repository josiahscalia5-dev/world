"""Video preparation before reconstruction: keyframes, overlay masks, exposure (VIDEO_ROADMAP V2)."""

import cv2
import numpy as np

from benchmarks.video_scenarios import build
from orbis.pipelines.video_prep import select_keyframes

W, H = 240, 180


def test_blurred_frames_are_not_selected():
    sc = build("blur_dup", n=24, width=W, height=H)
    sel = select_keyframes(sc.frames, max_frames=24)
    assert set(sel.indices).isdisjoint(sc.notes["blurred"])
    assert len(sel.indices) >= 8


def test_duplicates_are_dropped():
    sc = build("blur_dup", n=24, width=W, height=H)
    sel = select_keyframes(sc.frames, max_frames=24)
    dups = sc.notes["duplicates"]
    assert set(dups) <= set(sel.rejected["duplicate"])
    assert set(sel.indices).isdisjoint(dups)


def test_cut_starts_a_new_segment():
    sc = build("cut", n=24, width=W, height=H)
    sel = select_keyframes(sc.frames, max_frames=24)
    k = sc.notes["cut_index"]
    assert len(sel.segments) == 2
    assert sel.segments[0][-1] == k - 1 and sel.segments[1][0] == k
    assert any(i < k for i in sel.indices) and any(i >= k for i in sel.indices)


def test_all_blurry_input_still_returns_frames():
    sc = build("clean", n=12, width=W, height=H)
    kernel = np.full((1, 15), 1 / 15.0, np.float32)
    sel = select_keyframes([cv2.filter2D(f, -1, kernel) for f in sc.frames], max_frames=24)
    assert len(sel.indices) >= 3


def test_short_video_returns_everything_valid():
    sc = build("clean", n=5, width=W, height=H)
    sel = select_keyframes(sc.frames, max_frames=24)
    assert sel.indices == [0, 1, 2, 3, 4]


def test_selection_respects_the_frame_budget():
    sc = build("clean", n=24, width=W, height=H)
    sel = select_keyframes(sc.frames, max_frames=8)
    assert 6 <= len(sel.indices) <= 8
    assert sel.indices == sorted(set(sel.indices))


def test_a_static_hud_does_not_make_moving_frames_look_paused():
    sc = build("hud", n=24, width=W, height=H)
    sel = select_keyframes(sc.frames, max_frames=24)
    assert sel.rejected["duplicate"] == []
    assert len(sel.segments) == 1


def test_keyframes_are_spread_evenly_over_the_motion():
    sc = build("clean", n=24, width=W, height=H)  # constant-speed camera
    sel = select_keyframes(sc.frames, max_frames=12)
    gaps = np.diff(sel.indices)
    assert gaps.max() <= 3, sel.indices
