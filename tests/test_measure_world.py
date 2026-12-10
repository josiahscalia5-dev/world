"""The run summary that STATUS tables are built from: per-direction outcomes, revisits included."""

from benchmarks.measure_world import direction_class, expansion_summary


def test_direction_classes():
    assert direction_class({"phase": "ceiling", "view_key": "yaw0_pitch90"}) == "zenith"
    assert direction_class({"phase": "floor", "view_key": "yaw0_pitch-90"}) == "nadir"
    assert direction_class({"phase": "ceiling", "view_key": "yaw45_pitch38"}) == "ceiling"
    assert direction_class({"phase": "", "view_key": "yaw26_pitch52"}) == "greedy"


def test_summary_counts_the_last_attempt_per_direction():
    exp = [
        {"phase": "ring", "view_key": "yaw-36_pitch0", "accepted": False, "note": ""},
        {"phase": "ceiling", "view_key": "yaw0_pitch90", "accepted": False, "note": "alignment failed: x"},
        {"phase": "floor", "view_key": "yaw0_pitch-90", "accepted": True, "soft_accept": True},
        {"phase": "ring", "view_key": "yaw36_pitch0", "accepted": False, "skipped": True, "note": "nothing to reveal"},
        # revisit of the failed ring view succeeds
        {"phase": "ring", "view_key": "yaw-36_pitch0", "accepted": True,
         "align": {"field_used": True, "field_hole_shift_p95": 0.07}},
    ]
    s = expansion_summary(exp)
    assert s["view_keys_tried"] == 4 and s["accepted_views"] == 2 and s["soft_accepted"] == 1
    assert s["failed_views"] == ["yaw0_pitch90"]
    assert s["rejected_attempts"] == 2  # the first ring attempt and the zenith alignment failure
    assert s["by_class"]["zenith"]["failed"] == 1 and s["by_class"]["zenith"]["failed_keys"] == ["yaw0_pitch90"]
    assert s["by_class"]["ring"] == {"hard": 1, "soft": 0, "failed": 0, "skipped": 1, "failed_keys": []}
    assert s["by_class"]["nadir"]["soft"] == 1
    assert s["field_used_accepted"] == 1 and s["field_hole_shift_p95_max"] == 0.07
