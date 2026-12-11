"""Tests for orbis.inspect.sfm: camera-tracking quality on synthetic, exactly known cameras."""

import numpy as np

from orbis.inspect.sfm import filter_sparse_outliers, reprojection_errors, sfm_findings, triangulation_angles

K = np.array([[300.0, 0, 160], [0, 300.0, 120], [0, 0, 1]])
rng = np.random.default_rng(0)
PTS = np.c_[rng.uniform(-3, 3, 400), rng.uniform(-2, 2, 400), rng.uniform(4, 8, 400)]


def yaw_pose(x, yaw_deg):
    a = np.radians(yaw_deg)
    R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = R, [x, 0, 0]
    return M


def observe(poses, noise=0.0):
    sparse = {}
    for f, c2w in poses.items():
        w2c = np.linalg.inv(c2w)
        pc = PTS @ w2c[:3, :3].T + w2c[:3, 3]
        uv = np.c_[K[0, 0] * pc[:, 0] / pc[:, 2] + K[0, 2], K[1, 1] * pc[:, 1] / pc[:, 2] + K[1, 2]]
        ok = (pc[:, 2] > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < 320) & (uv[:, 1] >= 0) & (uv[:, 1] < 240)
        sparse[f] = (uv[ok] + rng.normal(0, noise, (ok.sum(), 2)), PTS[ok], np.nonzero(ok)[0])
    return sparse


def test_good_sideways_walk_is_clean():
    poses = {i: yaw_pose(0.25 * i, 0) for i in range(10)}
    r = sfm_findings(poses, K, observe(poses, 0.3), 10, (320, 240))
    assert r["registered_share"] == 1.0 and r["reproj_px_median"] < 1.0
    assert r["tri_angle_deg_median"] > 5 and not r["issues"], r["issues"]


def test_rotation_only_is_low_parallax():
    poses = {i: yaw_pose(0.0, 3 * i) for i in range(10)}
    sp = observe(poses)
    assert triangulation_angles(poses, sp).max() < 1e-3
    r = sfm_findings(poses, K, sp, 10, (320, 240))
    assert any(i["kind"] == "low_parallax" for i in r["issues"]) and r["yaw_span_deg"] > 20


def test_cut_and_lost_frames_are_reported():
    poses = {i: yaw_pose(0.25 * i, 0) for i in list(range(5)) + [11]}
    r = sfm_findings(poses, K, observe(poses), 14, (320, 240))
    kinds = {i["kind"] for i in r["issues"]}
    assert r["longest_unregistered_run"] == 6 and {"few_registered", "tracking_gap"} <= kinds


def test_outliers_are_measured_and_filtered():
    poses = {i: yaw_pose(0.25 * i, 0) for i in range(6)}
    sp = observe(poses, 0.2)
    uv, xyz, pid = sp[3]
    uv = uv.copy()
    uv[:40] += 25.0                       # 40 bad matches in frame 3
    sp[3] = (uv, xyz, pid)
    e = reprojection_errors(poses, K, sp)
    assert (e[3] > 20).sum() == 40
    r = sfm_findings(poses, K, sp, 6, (320, 240))
    assert r["reproj_px_per_frame"][3] < 2 or any(i["kind"] == "bad_frames" for i in r["issues"])
    clean, info = filter_sparse_outliers(poses, K, sp)
    assert info["removed"] == 40 and len(clean[3][0]) == len(uv) - 40
    assert sfm_findings(poses, K, clean, 6)["reproj_px_p90"] < 1.0
