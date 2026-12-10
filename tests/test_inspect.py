"""Tests for orbis.inspect (visual accuracy inspection) and orbis.correct (geometry corrections). Numpy only."""

import json

import numpy as np
import pytest
from PIL import Image

from orbis.camera import Camera
from orbis.correct import correct_mesh, correct_world, fill_small_holes, level_rotation, remove_floaters, remove_streaks
from orbis.inspect import compare_views, inspect_job, mesh_components, mesh_findings, panorama_findings, render_points
from orbis.inspect.mesh import boundary_loops

W = H = 96


def scene(cam):
    """A room seen from the origin: back wall at 4 m, floor 1 m below, a red box at 2 m. Depth-map style mesh,
    connected across the box edges, so it carries the usual depth streaks."""
    d = cam.pixel_rays()
    z_wall = 4.0 / d[..., 2]
    with np.errstate(divide="ignore"):
        t_floor = np.where(d[..., 1] > 1e-6, 1.0 / d[..., 1], np.inf)
    t = np.minimum(z_wall, t_floor)
    box = np.zeros((H, W), bool)
    box[30:60, 30:60] = True
    t = np.where(box, 2.0 / d[..., 2], t)
    pts = d * t[..., None]
    yy, xx = np.mgrid[0:H, 0:W]
    col = np.where((t == t_floor)[..., None], [0.45, 0.30, 0.18], [0.55, 0.6, 0.7])
    col = col * (0.85 + 0.3 * (((xx // 6) + (yy // 6)) % 2))[..., None]
    col = np.where(box[..., None], [0.8, 0.1, 0.1], col)
    idx = np.arange(H * W).reshape(H, W)
    a, b, c, e = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    faces = np.concatenate([np.stack([a, c, b], 1), np.stack([b, c, e], 1)])
    m = {"verts": pts.reshape(-1, 3).astype(np.float32), "faces": faces.astype(np.int64),
         "colors": np.clip(col, 0, 1).reshape(-1, 3).astype(np.float32),
         "face_view": np.zeros(len(faces), np.int32), "face_label": np.full(len(faces), -1, np.int16)}
    return m


def add_floaters(m, n=6, seed=0):
    rng = np.random.default_rng(seed)
    v, f = list(m["verts"]), list(m["faces"])
    for i in range(n):
        p = rng.uniform([-3, -3, 1], [3, 0, 6]) + (np.array([0, -6, 0]) if i < 3 else 0)   # 3 hang above the room
        base = len(v)
        v += [p, p + [0.05, 0, 0], p + [0, 0.05, 0]]
        f.append([base, base + 1, base + 2])
    out = dict(m)
    out["verts"] = np.asarray(v, np.float32)
    out["faces"] = np.asarray(f, np.int64)
    out["colors"] = np.concatenate([m["colors"], np.full((3 * n, 3), 0.5, np.float32)])
    out["face_view"] = np.zeros(len(f), np.int32)
    out["face_label"] = np.full(len(f), -1, np.int16)
    return out


@pytest.fixture
def cam():
    return Camera.from_fov(60.0, W, H)


def test_components_and_boundary_loops():
    f = np.array([[0, 1, 2], [2, 1, 3], [4, 5, 6]])
    comp, sizes = mesh_components(f, 7)
    assert list(sizes) == [2, 1] and comp[2] == 1 and comp[0] == comp[1] == 0
    loops = boundary_loops(f)
    assert sorted(len(l) for l in loops) == [3, 4]


def test_mesh_findings_flag_floaters_and_streaks(cam):
    m = add_floaters(scene(cam))
    r = mesh_findings(m["verts"], m["faces"], m["face_label"])
    kinds = {i["kind"]: i for i in r["issues"]}
    assert r["floater_components"] == 6 and r["floaters_outside_main"] >= 3
    assert "floaters" in kinds and kinds["floaters"]["fix"] == "remove_floaters"
    assert "streaks" in kinds and r["streak_faces"] > 100
    assert r["tilt_deg"] < 3


def test_corrections_remove_floaters_and_streaks_only(cam):
    m = add_floaters(scene(cam))
    m2, info = remove_floaters(m)
    assert info["removed_pieces"] == 6 and info["removed_faces"] == 6
    m3, s = remove_streaks(m2)
    r = mesh_findings(m3["verts"], m3["faces"], m3["face_label"])
    assert r["streak_area_share"] < 0.01 and r["floater_faces"] == 0
    # the wall, floor and box survive: well over 90% of the faces stay
    assert len(m3["faces"]) > 0.9 * len(scene(cam)["faces"])
    assert len(m3["colors"]) == len(m3["verts"]) and len(m3["face_label"]) == len(m3["faces"])


def test_small_hole_is_filled_but_outer_border_stays_open(cam):
    m = scene(cam)
    v = m["verts"]
    # punch a hole: drop the faces touching one wall vertex in the upper left
    hole_v = 10 * W + 10
    keep = ~(m["faces"] == hole_v).any(1)
    mh = {k: (m[k][keep] if k in ("faces", "face_view", "face_label") else m[k]) for k in m}
    before = len(boundary_loops(mh["faces"]))
    m2, info = fill_small_holes(mh)
    assert info["filled_holes"] == 1 and info["added_faces"] == 6
    assert len(boundary_loops(m2["faces"])) == before - 1
    assert len(m2["verts"]) == len(v) + 1 and len(m2["colors"]) == len(m2["verts"])


def test_level_rotation_fixes_a_tilted_floor(cam):
    m = scene(cam)
    a = np.radians(10)
    R = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    mt = dict(m)
    mt["verts"] = (m["verts"] @ R.T).astype(np.float32)
    r = mesh_findings(mt["verts"], mt["faces"], mt["face_label"])
    assert 7 < r["tilt_deg"] < 13 and any(i["kind"] == "tilt" for i in r["issues"])
    m2, log = correct_mesh(mt, fixes=(), level=True)
    assert log[-1]["step"] == "level_floor" and log[-1]["applied"]
    assert mesh_findings(m2["verts"], m2["faces"])["tilt_deg"] < 1.5
    assert np.allclose(level_rotation([0, -1, 0]), np.eye(3))


def test_point_render_matches_its_source(cam):
    m = scene(cam)
    rgb, depth, cov = render_points(m["verts"], m["colors"], cam)
    assert cov.mean() > 0.97
    c = compare_views(rgb, rgb, coverage=cov)
    assert c["score"] > 90 and not c["regions"]


def test_compare_views_names_the_error_kind(cam):
    m = scene(cam)
    src, _, cov = render_points(m["verts"], m["colors"], cam)
    # missing: the right third of the world was never built
    r = src.copy()
    cv = cov.copy()
    r[:, 64:] = 0
    cv[:, 64:] = False
    c = compare_views(src, r, coverage=cv, tile=8)
    assert c["shares"]["missing"] > 0.25 and c["regions"][0]["kind"] == "missing"
    assert c["regions"][0]["box_xyxy"][0] >= 56
    # colour: same structure, strong tint
    tint = np.clip(src.astype(int) + [60, 0, -40], 0, 255).astype(np.uint8)
    assert compare_views(src, tint, coverage=cov, tile=8)["shares"]["color"] > 0.5
    # blur: detail lost
    blur = np.asarray(Image.fromarray(src).resize((12, 12), Image.BILINEAR).resize((W, H), Image.BILINEAR))
    cb = compare_views(src, blur, coverage=cov, tile=8)
    assert cb["shares"]["blur"] + cb["shares"]["mismatch"] > 0.1
    assert compare_views(src, src, coverage=cov)["score"] > cb["score"]


def test_panorama_seam_and_unknown_area():
    h, w = 64, 128
    lon = (np.arange(w) + 0.5) / w * 2 * np.pi
    smooth = (127 + 80 * np.sin(lon))[None, :, None].repeat(h, 0).repeat(3, 2).astype(np.uint8)
    assert panorama_findings(smooth)["seam"] < 2 and not panorama_findings(smooth)["issues"]
    ramp = (40 + 180 * np.arange(w) / w)[None, :, None].repeat(h, 0).repeat(3, 2).astype(np.uint8)
    r = panorama_findings(ramp)
    assert r["seam"] > 6 and r["issues"][0]["kind"] == "seam"
    holes = smooth.copy()
    holes[20:44, 40:90] = 0
    assert panorama_findings(holes)["unknown_share"] > 0.1


def test_inspect_job_and_correct_world_end_to_end(cam, tmp_path):
    from orbis.inspect.__main__ import main
    m = add_floaters(scene(cam))
    job = tmp_path / "job"
    wd = job / "world"
    (wd / "views").mkdir(parents=True)
    np.savez_compressed(wd / "mesh.npz", **m)
    clean = scene(cam)
    src, _, _ = render_points(clean["verts"], clean["colors"], cam)
    Image.fromarray(src).save(wd / "views" / "000.png")
    (wd / "world.json").write_text(json.dumps({"meta": {}, "views": [{"id": 0, "camera": cam.to_dict(), "kind": "source",
                                                                        "prompt": "", "meta": {}}]}))
    rep = inspect_job(job)
    assert (job / "export" / "inspection.json").is_file()
    assert rep["views"] and rep["views"][0]["psnr"] > 20
    assert {"remove_floaters", "remove_streaks"} <= set(rep["corrections"])
    assert rep["issues"][0]["severity"] in ("high", "medium")
    s = correct_world(wd, rep["corrections"])
    assert (wd / "mesh_corrected.npz").is_file() and (wd / "corrections.json").is_file()
    assert s["after"]["floater_faces"] == 0 and s["after"]["streak_area_share"] < 0.01
    assert np.load(wd / "mesh.npz")["faces"].shape == m["faces"].shape          # original untouched
    assert main([str(job), "--fix"]) == 0


def test_open_floor_is_not_mistaken_for_streaks():
    # a grazing floor looks like a streak locally; only the band within ~2 degrees of the horizon may be flagged
    from orbis.inspect.mesh import streak_faces
    cam = Camera.from_fov(60.0, 256, 256)
    d = cam.pixel_rays()
    with np.errstate(divide="ignore"):
        tf = np.where(d[..., 1] > 1e-6, 1.6 / d[..., 1], np.inf)
    pts = (d * np.minimum(60 / d[..., 2], tf)[..., None]).reshape(-1, 3)
    idx = np.arange(256 * 256).reshape(256, 256)
    a, b, c, e = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    f = np.concatenate([np.stack([a, c, b], 1), np.stack([b, c, e], 1)])
    floor = (np.abs(pts[f][..., 1] - 1.6) < 1e-3).all(1)
    assert (streak_faces(pts, f) & floor).sum() / floor.sum() < 0.06
