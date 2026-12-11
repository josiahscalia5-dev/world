"""How closely does an image world match the scene its photo came from? (Duet, image reconstruction accuracy)

A known synthetic room is photographed from a source camera. The photo goes through the real image pipeline
(``image_to_world_view``) with a geometry model, and the world is then compared with the truth:

* at the source camera: the world's render against the photo itself (``orbis.inspect.compare_views``),
* at held-out cameras a short step away (strafe, dolly, turn, rise): render vs the true view (PSNR, coverage,
  inspection score) and render depth vs true depth (AbsRel),
* in 3D: the share of world mesh faces that are depth streaks, and depth error inside the object-edge band
  (where flying pixels come from).

Geometry models: ``oracle`` (true depth: measures the pipeline alone) and ``soft`` (true depth with the errors
monocular depth models really make: soft object edges, a low-frequency scale warp and noise). The soft model is
a stand-in until the real model runs here; its numbers are labelled simulated. Real models: ``--model moge`` (MoGe-2
ViT-S), ``moge-l`` (ViT-L, GPU), ``dav2`` (Depth Anything V2 Small); see docs/REAL_MODEL_TESTS.md.

    python -I benchmarks/image_accuracy.py [--model soft|oracle|moge|moge-l|dav2] [--snap] [--flatten] [--compare] [--out results/image_accuracy.json]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.synthetic import make_room  # noqa: E402
from orbis.camera import Camera, look_at  # noqa: E402
from orbis.correct.depth_edges import edge_band  # noqa: E402
from orbis.geometry.backproject import depth_to_points  # noqa: E402
from orbis.geometry.raster import render_mesh  # noqa: E402
from orbis.inspect.image import compare_views  # noqa: E402
from orbis.inspect.mesh import streak_faces  # noqa: E402
from orbis.models.backends import GeometryResult  # noqa: E402
from orbis.pipelines.core import Settings, image_to_world_view  # noqa: E402
from orbis.world import World  # noqa: E402

W, H, FOV = 320, 240, 65.0
DEVICE = "cpu"
# (seed, eye, target): source shots that frame furniture against walls, so there are object edges
SHOTS = [
    (0, (-0.3, 0.0, -1.8), (-0.6, 0.9, 2.0)),
    (1, (0.4, -0.1, -1.5), (1.0, 1.0, 1.4)),
    (2, (0.0, 0.2, -2.2), (1.4, 0.4, 3.0)),
    (3, (-1.0, -0.2, -0.5), (-1.5, 1.0, 2.2)),
]
HELD_OUT = {"strafe_0.25m": ((0.25, 0, 0), 0.0), "dolly_0.3m": ((0, 0, 0.3), 0.0),
            "turn_12deg": ((0, 0, 0), 12.0), "rise_0.15m": ((0, -0.15, 0), 0.0)}


def render_truth(room, cam):
    rgb, d, m, _ = render_mesh(room.verts, room.faces, room.colors, cam)
    return (np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8), np.where(m, d, np.inf).astype(np.float32), m


def soften(depth, valid, seed=0, edge_sigma=1.6, warp=0.05, noise=0.006):
    """True depth -> what a monocular model returns: edges blurred in inverse depth (the network predicts a
    smooth disparity), a smooth multiplicative warp and a little noise."""
    rng = np.random.default_rng(seed)
    inv = np.where(valid, 1.0 / depth, 0).astype(np.float32)
    w = cv2.GaussianBlur(valid.astype(np.float32), (0, 0), edge_sigma)
    inv_b = cv2.GaussianBlur(inv, (0, 0), edge_sigma) / np.maximum(w, 1e-6)
    d = 1.0 / np.maximum(inv_b, 1e-6)
    g = cv2.resize(rng.normal(0, 1, (3, 4)).astype(np.float32), depth.shape[::-1], interpolation=cv2.INTER_CUBIC)
    d = d * (1 + warp * g / max(np.abs(g).max(), 1e-6)) * (1 + noise * rng.normal(0, 1, depth.shape))
    return np.where(valid, d, np.inf).astype(np.float32)


class SimGeometry:
    def __init__(self, room, cam, mode, seed):
        self.room, self.cam, self.mode, self.seed = room, cam, mode, seed

    def get(self, task):
        assert task == "geometry"
        return self

    def __call__(self, image, fov_x=None, resolution_level=7):
        _, d, m = render_truth(self.room, self.cam)
        if self.mode == "soft":
            d = soften(d, m, self.seed)
        return GeometryResult(d, m, self.cam.K, None, True)


class RealGeometry:
    """A real geometry model (moge2-vits, moge2-vitl, depth-anything-v2-small) on the synthetic photo. Its depth is
    scaled to the true median (scale is reported, not scored) and the true intrinsics are kept, so the numbers
    measure shape: edges, flatness, relative depth. Loading downloads weights from huggingface.co the first time."""

    def __init__(self, name, room, cam, device="cpu"):
        from orbis.models.manager import ModelManager
        from orbis.registry import LicensePolicy
        self.mm = ModelManager(LicensePolicy(), device, 10.0, {"geometry": name})
        self.room, self.cam, self.name = room, cam, name
        self.scales = []

    def get(self, task):
        assert task == "geometry"
        return self

    def __call__(self, image, fov_x=None, resolution_level=7):
        model = self.mm.get("geometry")
        r = model(image, fov_x=self.cam.fov_x, resolution_level=resolution_level)
        _, d_gt, m_gt = render_truth(self.room, self.cam)
        valid = r.valid & m_gt
        d = np.where(r.valid, r.depth, np.inf)
        if not r.metric:  # relative model: affine in disparity, fit it to the truth (scale + shift)
            inv = 1.0 / np.maximum(d, 1e-6)
            A = np.stack([inv[valid], np.ones(valid.sum())], 1)
            sc, sh = np.linalg.lstsq(A, 1.0 / d_gt[valid], rcond=None)[0]
            d = 1.0 / np.maximum(sc * inv + sh, 1e-6)
        else:
            sc = float(np.median(d_gt[valid] / d[valid]))
            d = d * sc
        self.scales.append(round(float(sc), 4))
        return GeometryResult(np.where(valid, d, np.inf).astype(np.float32), valid, self.cam.K, None, True)


MODEL_NAMES = {"moge": "moge2-vits", "moge-l": "moge2-vitl", "dav2": "depth-anything-v2-small"}


def _absrel(pred, gt, mask):
    m = mask & np.isfinite(pred) & np.isfinite(gt) & (gt > 0)
    return None if not m.any() else round(float(np.mean(np.abs(pred[m] - gt[m]) / gt[m])), 4)


def _psnr(a, b, mask):
    if not mask.any():
        return None
    mse = float(np.mean((a[mask].astype(np.float64) - b[mask].astype(np.float64)) ** 2)) / 255.0 ** 2
    return round(10 * np.log10(1 / max(mse, 1e-10)), 2)


def seen_mask(src_cam, src_depth, cam, depth, rel=0.03):
    """Pixels of a held-out view whose surface point the source photo saw (in its frame and not hidden), so a
    held-out score judges the reconstruction, not what lies outside the photo."""
    H, W = depth.shape
    ok = np.isfinite(depth).reshape(-1)
    Pw = depth_to_points(np.where(np.isfinite(depth), depth, 1.0), cam).reshape(-1, 3)
    uv, z = src_cam.project(Pw)
    u, v = np.floor(uv[:, 0]).astype(int), np.floor(uv[:, 1]).astype(int)
    inside = ok & (z > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    seen = np.zeros(H * W, bool)
    i = np.flatnonzero(inside)
    zs = src_depth[v[i], u[i]]
    seen[i] = np.abs(zs - z[i]) < rel * z[i]
    return seen.reshape(H, W)


def world_y(depth, cam):
    """Height (world y, down) of each pixel's lifted point."""
    return depth_to_points(np.where(np.isfinite(depth), depth, 1.0), cam)[..., 1]


def measure_shot(seed, eye, target, model="soft", snap=False, flatten=False) -> dict:
    room = make_room(seed=seed)
    cam = Camera.from_fov(FOV, W, H, look_at(eye, target))
    photo, gt_d, gt_m = render_truth(room, cam)
    models = SimGeometry(room, cam, model, seed) if model in ("soft", "oracle") else \
        RealGeometry(MODEL_NAMES.get(model, model), room, cam, device=DEVICE)
    world = World({"mode": "image_accuracy"})
    t0 = time.time()
    v = image_to_world_view(world, photo, models, Settings(depth_edge_snap=snap, depth_plane_flatten=flatten,
                                                           sky_dilate_px=0))
    secs = time.time() - t0
    # the world's camera is the identity frame: express true cameras relative to the source
    to_src = np.linalg.inv(cam.c2w)
    mesh = world.mesh
    res = {"seed": seed, "seconds": round(secs, 2)}
    if isinstance(models, RealGeometry):
        res["model_scale_to_truth"] = models.scales
    src_rgb, src_d, src_m, _ = render_mesh(mesh.verts, mesh.faces, mesh.colors, v.camera)
    src8 = (np.clip(src_rgb, 0, 1) * 255 + 0.5).astype(np.uint8)
    rep = compare_views(photo, src8, coverage=src_m, mask=gt_m)
    band = edge_band(gt_d, gt_m, 0.04, 3)
    used = v.depth
    res["source"] = {"psnr": rep["psnr"], "coverage": rep["coverage"], "score": rep["score"],
                     "depth_absrel": _absrel(used, gt_d, gt_m), "edge_band_absrel": _absrel(used, gt_d, band),
                     "edge_band_share": round(float(band.mean()), 4)}
    y_true = world_y(gt_d, cam)
    y_used = world_y(used, cam)
    fl = gt_m & (np.abs(y_true - 1.5) < 0.02) & np.isfinite(y_used)
    res["source"]["floor_rms_cm"] = round(float(np.sqrt(np.mean((y_used[fl] - 1.5) ** 2))) * 100, 2) if fl.any() else None
    st = streak_faces(mesh.verts, mesh.faces, eye=v.camera.center)
    res["streak_face_share"] = round(float(np.mean(st)) if len(st) else 0.0, 4)
    views = {}
    for name, (off, yaw) in HELD_OUT.items():
        c2w = cam.c2w.copy()
        c2w[:3, 3] = c2w[:3, 3] + c2w[:3, :3] @ np.asarray(off, float)
        if yaw:
            a = np.radians(yaw)
            Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
            c2w[:3, :3] = c2w[:3, :3] @ Ry
        tcam = Camera(cam.K, c2w, W, H)
        gt_rgb, gtd, gtm = render_truth(room, tcam)
        wcam = Camera(cam.K, to_src @ c2w, W, H)
        rgb, d, m, _ = render_mesh(mesh.verts, mesh.faces, mesh.colors, wcam)
        r8 = (np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)
        seen = seen_mask(cam, gt_d, tcam, gtd) & gtm
        both = m & seen
        rep = compare_views(gt_rgb, r8, coverage=m, mask=seen)
        views[name] = {"psnr": _psnr(r8, gt_rgb, both), "coverage": rep["coverage"], "score": rep["score"],
                       "artifact_share": rep["shares"]["artifact"], "mismatch_share": rep["shares"]["mismatch"],
                       "depth_absrel": _absrel(d, gtd, both)}
    res["held_out"] = views
    keys = ("psnr", "score", "depth_absrel")
    res["held_out_mean"] = {k: round(float(np.mean([x[k] for x in views.values() if x[k] is not None])), 4) for k in keys}
    return res


def run(model="soft", snap=False, flatten=False) -> dict:
    shots = [measure_shot(s, e, t, model, snap, flatten) for s, e, t in SHOTS]
    mean = lambda f: round(float(np.mean([f(r) for r in shots])), 4)
    return {"model": model, "simulated": model in ("soft", "oracle"), "depth_edge_snap": snap,
            "depth_plane_flatten": flatten,
            "summary": {"held_out_psnr": mean(lambda r: r["held_out_mean"]["psnr"]),
                        "held_out_score": mean(lambda r: r["held_out_mean"]["score"]),
                        "held_out_depth_absrel": mean(lambda r: r["held_out_mean"]["depth_absrel"]),
                        "source_psnr": mean(lambda r: r["source"]["psnr"]),
                        "edge_band_absrel": mean(lambda r: r["source"]["edge_band_absrel"]),
                        "source_depth_absrel": mean(lambda r: r["source"]["depth_absrel"]),
                        "floor_rms_cm": mean(lambda r: r["source"]["floor_rms_cm"] or 0.0),
                        "streak_face_share": mean(lambda r: r["streak_face_share"])},
            "shots": shots}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="soft", choices=["soft", "oracle", "moge", "moge-l", "dav2"])
    ap.add_argument("--device", default="cpu", help="cuda on a GPU computer")
    ap.add_argument("--snap", action="store_true", help="snap soft depth edges to colour edges first")
    ap.add_argument("--flatten", action="store_true", help="flatten floor, walls and other planes first")
    ap.add_argument("--compare", action="store_true", help="run plain, --snap, --flatten and both; print all")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    global DEVICE
    DEVICE = a.device
    combos = [(False, False), (True, False), (False, True), (True, True)] if a.compare else [(a.snap, a.flatten)]
    runs = [run(a.model, sn, fl) for sn, fl in combos]
    for r in runs:
        print(json.dumps({"model": r["model"], "snap": r["depth_edge_snap"], "flatten": r["depth_plane_flatten"],
                          **r["summary"]}))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(runs if a.compare else runs[0], indent=1))


if __name__ == "__main__":
    main()
