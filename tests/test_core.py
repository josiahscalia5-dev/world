"""Fast tests (no model downloads): geometry, rendering, IO, memory, budget, licenses."""

import json
import os

import numpy as np
import pytest

from orbis.budget import BudgetPolicy, ComputeBudgetExceeded, CostEstimate, SpendGuard, SpendingBlocked, StageEstimate
from orbis.camera import Camera, CameraPath, look_at, quat_wxyz_to_rotmat, rotmat_to_quat_wxyz, yaw_pitch_pose
from orbis.geometry.align import fit_scale_shift, harmonic_fill
from orbis.geometry.backproject import depth_to_mesh, depth_to_points
from orbis.geometry.gaussians import GaussianCloud, gaussians_from_rgbd
from orbis.geometry.mesh_ops import mesh_stats, repair_mesh
from orbis.geometry.raster import render_gaussians, render_mesh
from orbis.geometry.tsdf import TSDFVolume
from orbis.memory.spatial_memory import FREE, OCC, UNKNOWN, SpatialMemory
from orbis.registry import LicensePolicy, ModelCard, Registry
from orbis.world import MeshData


def _plane_scene(W=96, H=72, z=2.0):
    cam = Camera.from_fov(60, W, H)
    depth = np.full((H, W), z, np.float32)
    rng = np.random.default_rng(0)
    img = (rng.random((H, W, 3)) * 255).astype(np.uint8)
    return cam, depth, img


def test_camera_projection_roundtrip():
    cam = Camera.from_fov(70, 64, 48, look_at([0.3, -0.2, 0.1], [1, 0, 3]))
    d = np.full((48, 64), 3.0)
    P = depth_to_points(d, cam)
    uv, z = cam.project(P.reshape(-1, 3))
    u, v = np.meshgrid(np.arange(64) + 0.5, np.arange(48) + 0.5)
    assert np.allclose(uv[:, 0], u.reshape(-1), atol=1e-6)
    assert np.allclose(z, 3.0, atol=1e-6)


def test_quaternion_roundtrip():
    R = np.array([yaw_pitch_pose([0, 0, 0], y, p)[:3, :3] for y in (-170, -30, 0, 45, 179) for p in (-60, 0, 30)])
    assert np.allclose(quat_wxyz_to_rotmat(rotmat_to_quat_wxyz(R)), R, atol=1e-8)


def test_yaw_convention():
    # positive yaw turns right (+x), positive pitch looks up (-y in OpenCV world)
    assert np.allclose(yaw_pitch_pose([0, 0, 0], 90)[:3, 2], [1, 0, 0], atol=1e-9)
    assert yaw_pitch_pose([0, 0, 0], 0, 30)[1, 2] < 0


def test_mesh_render_reproduces_source_view():
    cam, depth, img = _plane_scene()
    V, F, C, _ = depth_to_mesh(depth, img, cam)
    rgb, z, mask, _ = render_mesh(V, F, C, cam)
    # pixel centres coincide with vertices -> exact reproduction where covered
    inner = np.zeros_like(mask)
    inner[1:-1, 1:-1] = True
    assert mask[inner].all()
    assert np.allclose(rgb[inner], img[inner] / 255.0, atol=1e-4)
    assert np.allclose(z[inner], 2.0, atol=1e-5)


def test_mesh_cut_at_discontinuity():
    cam, depth, img = _plane_scene()
    depth[:, 48:] = 6.0  # step edge
    V, F, C, _ = depth_to_mesh(depth, img, cam, rel_thresh=0.05)
    zs = V[F][:, :, 2]
    assert (zs.max(1) / zs.min(1) < 1.1).all()  # no triangle bridges the step


def test_gaussian_render_and_ply_roundtrip(tmp_path):
    cam, depth, img = _plane_scene()
    P = depth_to_points(depth, cam)
    g = gaussians_from_rgbd(P, img, np.ones(depth.shape, bool), cam)
    rgb, d, alpha = render_gaussians(g, cam)
    assert (alpha[4:-4, 4:-4] > 0.95).all()
    assert np.nanmedian(np.abs(d[4:-4, 4:-4] - 2.0)) < 0.01
    g.save_ply(tmp_path / "a.ply")
    g2 = GaussianCloud.load_ply(tmp_path / "a.ply")
    assert np.allclose(g2.means, g.means, atol=1e-6)
    assert np.allclose(g2.scales, g.scales, rtol=1e-4)
    assert np.allclose(np.abs((g2.quats * g.quats).sum(1)), 1, atol=1e-5)
    assert np.allclose(g2.colors, g.colors, atol=1e-5)
    g.save_ply(tmp_path / "b.ply", y_up=True)
    g3 = GaussianCloud.load_ply(tmp_path / "b.ply", y_up=True)
    assert np.allclose(g3.means, g.means, atol=1e-6)
    g.save_splat(tmp_path / "a.splat")
    assert os.path.getsize(tmp_path / "a.splat") == 32 * len(g)


def test_fit_scale_and_harmonic_fill():
    rng = np.random.default_rng(1)
    t = rng.uniform(1, 5, (50, 50))
    p = t / 2.5
    p[:5] *= 3  # outliers
    fit = fit_scale_shift(p, t, np.ones_like(t, bool))
    assert abs(fit["scale"] - 2.5) < 0.05
    vals = np.zeros((40, 40))
    known = np.zeros((40, 40), bool)
    known[:, :10] = True
    vals[:, :10] = 1.0
    known[:, 30:] = True
    vals[:, 30:] = 3.0
    out = harmonic_fill(vals, known, np.ones_like(known))
    mid = out[20, 10:30]
    assert np.all(np.diff(mid) > 0) and 1.0 < mid[0] < mid[-1] < 3.0  # smooth ramp between boundaries


def test_spatial_memory_states_and_nbv():
    cam, depth, img = _plane_scene(z=3.0)
    mem = SpatialMemory(voxel=0.1, far=10)
    mem.integrate(depth, np.ones(depth.shape, bool), cam, img, stride=2)
    s = mem.state(np.array([[0, 0, 1.5], [0, 0, 3.02], [0, 0, -2.0]]))
    assert list(s) == [FREE, OCC, UNKNOWN]
    fwd = mem.reveal_fraction(cam)
    back = mem.reveal_fraction(cam.with_pose(yaw_pitch_pose([0, 0, 0], 180)))
    assert fwd["overlap"] > 0.8 and back["reveal"] > 0.8
    best, scores = mem.next_best_view([cam.with_pose(yaw_pitch_pose([0, 0, 0], a)) for a in (0, 30, 180)], min_overlap=0.2)
    assert best == 1  # reveals new space but still overlaps known geometry
    assert mem.check_path([cam.with_pose(look_at([0, 0, 3.0], [0, 0, 5]))], radius=0.1) == [0]


def test_mesh_repair_and_stats():
    cam, depth, img = _plane_scene()
    V, F, C, _ = depth_to_mesh(depth, img, cam)
    n = len(F)
    m = MeshData(V, F, C, np.zeros(n, np.int32), np.full(n, -1, np.int16))
    # add a floating sliver triangle + a duplicate face
    extra_v = np.array([[5, 5, 5], [5.001, 5, 5], [5, 9, 5]], np.float32)
    m2 = MeshData.concat([m, MeshData(extra_v, np.array([[0, 1, 2]]), np.ones((3, 3), np.float32),
                                       np.zeros(1, np.int32), np.full(1, -1, np.int16))])
    m2.faces = np.concatenate([m2.faces, m2.faces[:1]])
    m2.face_view = np.concatenate([m2.face_view, m2.face_view[:1]])
    m2.face_label = np.concatenate([m2.face_label, m2.face_label[:1]])
    st = mesh_stats(m2)
    assert st["components"] == 2
    r, rep = repair_mesh(m2, min_component_faces=10)
    assert r.n_faces == n and rep["removed_duplicates"] == 1
    assert mesh_stats(r)["components"] == 1


def test_tsdf_plane():
    cam, depth, img = _plane_scene(W=64, H=48, z=2.0)
    vol = TSDFVolume([-1.5, -1.2, 1.0], [1.5, 1.2, 3.0], 0.05)
    vol.integrate(depth, img, cam)
    m = vol.extract_mesh()
    assert m.n_faces > 100
    assert np.abs(np.median(m.verts[:, 2]) - 2.0) < 0.05


def test_camera_path_sampling():
    p = CameraPath.look_around([0, 0, 0], 180, 0, 5, np.eye(3), 64, 48)
    cams = p.sample(9)
    assert len(cams) == 9
    yaws = [np.degrees(np.arctan2(c.forward[0], c.forward[2])) for c in cams]
    assert np.allclose(yaws[0], -90, atol=1e-6) and np.allclose(yaws[-1], 90, atol=1e-6)
    assert np.all(np.diff(yaws) > 0)
    j = json.loads(p.to_json(4))
    assert len(j["frames"]) == 4


def test_spend_guard_fail_closed(tmp_path, monkeypatch):
    g = SpendGuard(BudgetPolicy(), tmp_path / "ledger.jsonl")
    with pytest.raises(SpendingBlocked):
        g.authorize("job1", "api", 0.01)  # paid disabled by default
    with pytest.raises(SpendingBlocked):
        g.authorize("job1", "api", None)  # unknown price always blocked
    g2 = SpendGuard(BudgetPolicy(allow_paid=True, max_usd_per_job=1.0, max_usd_per_month=2.0), tmp_path / "ledger.jsonl")
    with pytest.raises(SpendingBlocked):
        g2.authorize("job1", "api", 0.5)  # no explicit per-job authorisation token
    monkeypatch.setenv("ORBIS_SPEND_AUTHORIZATION", "job1")
    g2.authorize("job1", "api", 0.5)
    with pytest.raises(SpendingBlocked):
        g2.authorize("job1", "api", 1.5)  # over per-job cap
    g2.record("job1", "api", 1.8)
    with pytest.raises(SpendingBlocked):
        g2.authorize("job1", "api", 0.5)  # monthly cap
    est = CostEstimate([StageEstimate("x", "y", 1, 7200)])
    with pytest.raises(ComputeBudgetExceeded):
        g.check_job("job2", est)
    g.check_job("job3", CostEstimate([StageEstimate("x", "y", 1, 10)]))  # free + fast: allowed


def test_license_policy_blocks_noncommercial():
    reg = Registry()
    reg.register(ModelCard("nc", "depth", "x", "CC-BY-NC-4.0", "no", priority=99), lambda **k: "nc")
    reg.register(ModelCard("ok", "depth", "y", "MIT", "yes", priority=1), lambda **k: "ok")
    reg.register(ModelCard("capped", "depth", "z", "Stability Community", "revenue_cap", priority=50), lambda **k: "capped")
    reg.register(ModelCard("paid", "depth", "api", "commercial API", "yes", priority=100, paid=True), lambda **k: "paid")
    card, _ = reg.select("depth", LicensePolicy(), "cpu")
    assert card.name == "ok"
    card, _ = reg.select("depth", LicensePolicy(accept_revenue_capped=True), "cpu")
    assert card.name == "capped"
    card, _ = reg.select("depth", LicensePolicy(mode="research"), "cpu")
    assert card.name == "nc"
