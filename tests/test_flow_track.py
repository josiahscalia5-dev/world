"""Flow + depth PnP fallback tracker (Claude Duet, video V3): flat-shaded, weak-texture and cut clips that COLMAP
cannot reconstruct still make a world."""

from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.video_metrics import reconstruction_metrics
from benchmarks.video_scenarios import build
from orbis.config import Config
from orbis.pipelines import video
from orbis.pipelines.flow_track import track_with_depth

W, H = 320, 240


def _noisy_depth(sc, noise=0.1, seed=1):
    g = 1 + np.random.default_rng(seed).uniform(-noise, noise, len(sc.frames))
    return lambda i: (np.where(np.isfinite(sc.depths[i]), sc.depths[i] * g[i], np.inf), np.isfinite(sc.depths[i]))


def _pose_errors(sc, r):
    ids = r["registered"]
    T0 = sc.cams[ids[0]].c2w
    pos = [np.linalg.norm((T0 @ r["poses"][i])[:3, 3] - sc.cams[i].c2w[:3, 3]) for i in ids]
    rot = [np.degrees(np.arccos(np.clip((np.trace((T0 @ r["poses"][i])[:3, :3].T @ sc.cams[i].c2w[:3, :3]) - 1) / 2,
                                        -1, 1))) for i in ids]
    return max(pos), max(rot)


@pytest.mark.parametrize("name,max_pos,max_rot", [("clean", 0.1, 1.5), ("cel", 0.15, 2.5), ("lowtex", 0.35, 5.0)])
def test_tracks_clips_that_sfm_cannot(name, max_pos, max_rot):
    sc = build(name, n=24, width=W, height=H)  # the camera moves 2 m; depth has a +-10 % scale error per frame
    r = track_with_depth(sc.frames, _noisy_depth(sc), sc.cams[0].K, log=lambda *a: None)
    assert len(r["registered"]) == 24
    pos, rot = _pose_errors(sc, r)
    assert pos < max_pos and rot < max_rot, (pos, rot)
    uv, xyz, pid = r["sparse"][5]
    assert len(uv) > 30 and uv.shape == (len(xyz), 2) and len(pid) == len(xyz)


def test_a_cut_ends_the_run_and_the_longest_run_is_kept():
    sc = build("cut", n=24, width=W, height=H)
    r = track_with_depth(sc.frames, _noisy_depth(sc), sc.cams[0].K, log=lambda *a: None)
    assert r["runs"] == [[0, 11], [12, 23]]
    assert len(r["registered"]) == 12
    assert all(len(r["sparse"][i][0]) == 0 for i in range(24) if i not in r["registered"])


def test_nothing_to_track_is_a_clear_failure():
    flat = [np.full((H, W, 3), 128, np.uint8)] * 4
    with pytest.raises(RuntimeError, match="no two neighbouring frames"):
        track_with_depth(flat, lambda i: (np.ones((H, W)), np.ones((H, W), bool)), np.eye(3), log=lambda *a: None)


class _SfMFails:
    def __init__(self, sc):
        self.sc = sc
        self.stack = np.stack([f.astype(np.float32) for f in sc.frames])
        self.g = 1 + np.random.default_rng(1).uniform(-0.1, 0.1, len(sc.frames))
        self.calls = 0

    def run_sfm(self, frames, work, log=print, mask=None):
        raise RuntimeError("SfM failed: no reconstruction (too little texture/parallax?)")

    def geometry(self, frame, fov_x=None, resolution_level=None):
        self.calls += 1
        i = int(np.argmin(np.abs(self.stack - frame.astype(np.float32)).mean(axis=(1, 2, 3))))
        d = self.sc.depths[i] * self.g[i]
        return SimpleNamespace(depth=np.where(np.isfinite(d), d, np.inf).astype(np.float32), valid=np.isfinite(d),
                               K=self.sc.cams[0].K.copy())


@pytest.mark.parametrize("name", ["cel", "lowtex"])
def test_video_to_world_falls_back_to_flow_tracking(monkeypatch, name):
    sc = build(name, n=16, width=W, height=H)
    fake = _SfMFails(sc)
    monkeypatch.setattr(video, "run_sfm", fake.run_sfm)
    world = video.video_to_world(sc.name, SimpleNamespace(get=lambda n: fake.geometry), Config().settings,
                                 frames=sc.frames, log=lambda *a: None)
    assert world.meta["tracking"] == "flow"
    q = world.meta["sfm_quality"]
    assert q["fallback_tracker"]["kind"] == "flow" and "fallback_tracking" in [i["kind"] for i in q["issues"]]
    assert len(world.views) == 16 and len(world.mesh.faces) > 1000
    assert fake.calls <= 16 + 1  # depth for tracking is reused, not computed twice
    m = reconstruction_metrics(world, sc.cams, sc.depths)
    assert m["pose_ate_rmse_m"] < 0.15 and m["depth_delta1"] > 0.9, m


def test_every_segment_of_a_cut_video_becomes_a_world(monkeypatch):
    sc = build("cut", n=24, width=W, height=H)
    fake = _SfMFails(sc)
    monkeypatch.setattr(video, "run_sfm", fake.run_sfm)
    worlds = video.video_to_worlds(sc.name, SimpleNamespace(get=lambda n: fake.geometry), Config().settings,
                                   frames=sc.frames, log=lambda *a: None)
    assert [w.meta["segment"]["frames"] for w in worlds] == [[0, 11], [12, 23]]
    for w in worlds:
        lo, hi = w.meta["segment"]["frames"]
        assert all(lo <= v.id <= hi for v in w.views) and len(w.mesh.faces) > 1000
        m = reconstruction_metrics(w, sc.cams, sc.depths)
        assert m["pose_ate_rmse_m"] < 0.1, m
