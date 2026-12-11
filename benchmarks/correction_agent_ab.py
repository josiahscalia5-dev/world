"""Does the image-world correction agent pick better than any fixed setting? (Duet, second account)

Each shot: a known synthetic room, one photo, a depth map from a (simulated) depth model, and true views from four
held-out cameras (``benchmarks/image_accuracy.HELD_OUT``; the agent never sees them: its probe cameras are other
moves). Every shot is lifted five ways with the real image pipeline:

  none, snap, flatten, snap+flatten (fixed settings) and agent (``orbis.agents.image_correction``),

and scored against the truth exactly as ``benchmarks/image_accuracy.py`` scores a world: held-out PSNR on pixels the
photo saw, held-out coverage, held-out depth AbsRel, source-view PSNR, depth error in the object-edge band and floor
flatness. "best fixed" is the single setting with the best mean over all shots; "per-shot oracle" picks, for each
shot, the variant with the best held-out PSNR using the truth (an upper bound no real agent reaches).

Depth models: ``soft`` (the simulated monocular model of image_accuracy.py), ``soft-hard`` (the same with softer
edges, a stronger warp and more noise), ``oracle`` (true depth: the agent must not make a perfect world worse).
These three are simulated. ``dav2`` runs the real Depth Anything V2 Small (Apache-2.0) on each synthetic photo,
fitted to the true depth by scale and shift; it downloads weights from Hugging Face the first time.

    python -I benchmarks/correction_agent_ab.py --models soft soft-hard oracle --shots 12 --out results/correction_agent_ab.json [--pictures DIR]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.image_accuracy import (FOV, H, HELD_OUT, SHOTS, W, _absrel, _psnr, render_truth,  # noqa: E402
                                       seen_mask, soften, world_y)
from benchmarks.synthetic import make_room  # noqa: E402
from orbis.agents.image_correction import AgentConfig, CorrectingModels  # noqa: E402
from orbis.agents.region_correction import RegionCorrectingModels  # noqa: E402
from orbis.camera import Camera, look_at  # noqa: E402
from orbis.correct.depth_edges import edge_band  # noqa: E402
from orbis.geometry.raster import render_mesh  # noqa: E402
from orbis.inspect.image import compare_views  # noqa: E402
from orbis.models.backends import GeometryResult  # noqa: E402
from orbis.pipelines.core import Settings, image_to_world_view  # noqa: E402
from orbis.world import World  # noqa: E402

VARIANTS = {"none": (False, False), "snap": (True, False), "flatten": (False, True), "snap+flatten": (True, True)}
DEGRADE = {"soft": {}, "soft-hard": {"edge_sigma": 2.6, "warp": 0.10, "noise": 0.010}}


def extra_shots(n: int, seed0: int = 100):
    """More source shots, drawn the same way for every run: a camera inside the room looking at a wall with
    furniture in front of it (the room is 6 x 3 x 7 m, floor at y = +1.5)."""
    rng = np.random.default_rng(seed0)
    out = []
    for i in range(n):
        eye = (rng.uniform(-1.6, 1.6), rng.uniform(-0.4, 0.3), rng.uniform(-2.6, 0.4))
        target = (rng.uniform(-2.0, 2.0), rng.uniform(0.2, 1.1), rng.uniform(1.0, 3.2))
        out.append((10 + i, eye, target))
    return out


class _Sim:
    def __init__(self, room, cam, model, seed):
        self.room, self.cam, self.model, self.seed = room, cam, model, seed

    def get(self, task):
        assert task == "geometry"
        return self

    def __call__(self, image, fov_x=None, resolution_level=7):
        _, d, m = render_truth(self.room, self.cam)
        if self.model != "oracle":
            d = soften(d, m, self.seed, **DEGRADE[self.model])
        return GeometryResult(d, m, self.cam.K, None, True)


REAL = {"dav2": "depth-anything-v2-small"}  # Apache-2.0; MoGe-2 weights are CC BY-NC-SA now, so not used
_REAL_CACHE: dict = {}


class _Real:
    """A real depth model on the synthetic photo, through image_accuracy.RealGeometry: a relative model is fitted to
    the true depth (scale + shift in disparity) and the true intrinsics are kept, so the run measures shape errors
    (edges, flatness), not scale. The model runs once per shot; every variant and the agent get the same depth."""

    def __init__(self, room, cam, model, seed):
        self.room, self.cam, self.model, self.seed = room, cam, model, seed

    def get(self, task):
        assert task == "geometry"
        return self

    def __call__(self, image, fov_x=None, resolution_level=7):
        key = (self.model, self.seed)
        if key not in _REAL_CACHE:
            from benchmarks.image_accuracy import RealGeometry
            rg = _REAL_CACHE.setdefault(("_mm", self.model), RealGeometry(REAL[self.model], self.room, self.cam))
            rg.room, rg.cam = self.room, self.cam
            _REAL_CACHE[key] = rg(image, resolution_level=resolution_level)
        return _REAL_CACHE[key]


def _geometry(room, cam, model, seed):
    return (_Real if model in REAL else _Sim)(room, cam, model, seed)


def _held_out_cams(cam):
    for name, (off, yaw) in HELD_OUT.items():
        c2w = cam.c2w.copy()
        c2w[:3, 3] = c2w[:3, 3] + c2w[:3, :3] @ np.asarray(off, float)
        if yaw:
            a = np.radians(yaw)
            Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
            c2w[:3, :3] = c2w[:3, :3] @ Ry
        yield name, Camera(cam.K, c2w, W, H)


def score_world(world, v, room, cam, photo, gt_d, gt_m, keep_renders=False) -> dict:
    """The scoring of benchmarks/image_accuracy.measure_shot, plus held-out coverage."""
    to_src = np.linalg.inv(cam.c2w)
    mesh = world.mesh
    src_rgb, _, src_m, _ = render_mesh(mesh.verts, mesh.faces, mesh.colors, v.camera)
    src8 = (np.clip(src_rgb, 0, 1) * 255 + 0.5).astype(np.uint8)
    rep = compare_views(photo, src8, coverage=src_m, mask=gt_m)
    band = edge_band(gt_d, gt_m, 0.04, 3)
    used = v.depth
    y_true, y_used = world_y(gt_d, cam), world_y(used, cam)
    fl = gt_m & (np.abs(y_true - 1.5) < 0.02) & np.isfinite(y_used)
    res = {"source_psnr": rep["psnr"], "depth_absrel": _absrel(used, gt_d, gt_m),
           "edge_band_absrel": _absrel(used, gt_d, band),
           "floor_rms_cm": round(float(np.sqrt(np.mean((y_used[fl] - 1.5) ** 2))) * 100, 2) if fl.any() else None}
    views, renders = {}, {}
    for name, tcam in _held_out_cams(cam):
        gt_rgb, gtd, gtm = render_truth(room, tcam)
        wcam = Camera(cam.K, to_src @ tcam.c2w, W, H)
        rgb, d, m, _ = render_mesh(mesh.verts, mesh.faces, mesh.colors, wcam)
        r8 = (np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)
        seen = seen_mask(cam, gt_d, tcam, gtd) & gtm
        both = m & seen
        views[name] = {"psnr": _psnr(r8, gt_rgb, both),
                       "coverage": round(float(both.sum()) / max(int(seen.sum()), 1), 4),
                       "depth_absrel": _absrel(d, gtd, both)}
        if keep_renders:
            renders[name] = (gt_rgb, r8, m, seen)
    res["held_out"] = views
    for k in ("psnr", "coverage", "depth_absrel"):
        vals = [x[k] for x in views.values() if x[k] is not None]
        res["held_out_" + k] = round(float(np.mean(vals)), 4) if vals else None
    if keep_renders:
        res["_renders"] = renders
    return res


def run_shot(seed, eye, target, model, cfg, keep_renders=False) -> dict:
    room = make_room(seed=seed)
    cam = Camera.from_fov(FOV, W, H, look_at(eye, target))
    photo, gt_d, gt_m = render_truth(room, cam)
    if gt_m.mean() < 0.5:
        return {}
    out = {"seed": seed, "eye": [round(x, 3) for x in eye], "target": [round(x, 3) for x in target], "variants": {}}
    for name, (snap, flat) in VARIANTS.items():
        w = World({"mode": "agent_ab"})
        s = Settings(depth_edge_snap=snap, depth_plane_flatten=flat, sky_dilate_px=0)
        t0 = time.time()
        v = image_to_world_view(w, photo, _geometry(room, cam, model, seed), s)
        r = score_world(w, v, room, cam, photo, gt_d, gt_m, keep_renders)
        r["seconds"] = round(time.time() - t0, 2)
        out["variants"][name] = r
    w = World({"mode": "agent_ab"})
    s = Settings(sky_dilate_px=0)
    cm = CorrectingModels(_geometry(room, cam, model, seed), s, cfg)
    t0 = time.time()
    v = image_to_world_view(w, photo, cm, s)
    secs = time.time() - t0
    r = score_world(w, v, room, cam, photo, gt_d, gt_m, keep_renders)
    r["seconds"] = round(secs, 2)
    r["report"] = cm.reports[0]
    out["variants"]["agent"] = r
    out["agent_chose"] = cm.reports[0]["chosen"]
    if REGION:
        w = World({"mode": "agent_ab"})
        rm = RegionCorrectingModels(_geometry(room, cam, model, seed), s)
        t0 = time.time()
        v = image_to_world_view(w, photo, rm, s)
        secs = time.time() - t0
        r = score_world(w, v, room, cam, photo, gt_d, gt_m, keep_renders)
        r["seconds"] = round(secs, 2)
        r["report"] = rm.reports[0]
        out["variants"]["region"] = r
        out["region_chose"] = rm.reports[0]["chosen"]
    fixed = {k: out["variants"][k]["held_out_psnr"] for k in VARIANTS}
    out["oracle_pick"] = max(fixed, key=lambda k: fixed[k])
    out["_ctx"] = (room, cam, photo) if keep_renders else None
    return out


REGION = False


def summarise(shots, model) -> dict:
    names = list(VARIANTS) + ["agent"] + (["region"] if shots and "region" in shots[0]["variants"] else [])
    keys = ("held_out_psnr", "held_out_coverage", "held_out_depth_absrel", "source_psnr", "edge_band_absrel",
            "floor_rms_cm", "depth_absrel")
    mean = {n: {k: round(float(np.mean([s["variants"][n][k] for s in shots if s["variants"][n][k] is not None])), 4)
                for k in keys} for n in names}
    best_fixed = max(VARIANTS, key=lambda n: mean[n]["held_out_psnr"])
    oracle = round(float(np.mean([s["variants"][s["oracle_pick"]]["held_out_psnr"] for s in shots])), 4)
    agent = [s["variants"]["agent"]["held_out_psnr"] for s in shots]
    none = [s["variants"]["none"]["held_out_psnr"] for s in shots]
    diffs = np.array(agent) - np.array(none)
    return {"model": model, "shots": len(shots), "mean": mean, "best_fixed": best_fixed,
            "per_shot_oracle_held_out_psnr": oracle,
            "agent_vs_none_db": {"mean": round(float(diffs.mean()), 3), "wins": int((diffs > 0.05).sum()),
                                 "losses": int((diffs < -0.05).sum()), "ties": int((np.abs(diffs) <= 0.05).sum()),
                                 "worst": round(float(diffs.min()), 3), "best": round(float(diffs.max()), 3)},
            "agent_choices": {c: sum(1 for s in shots if s["agent_chose"] == c) for c in ["none"] + list(VARIANTS)[1:]},
            "agent_matches_oracle_pick": sum(1 for s in shots if s["agent_chose"] == s["oracle_pick"]),
            **({"region_vs_none_db": _vs(shots, "region", "none"), "region_vs_agent_db": _vs(shots, "region", "agent"),
                "region_choices": {c: sum(1 for s in shots if s["region_chose"] == c)
                                   for c in sorted({s["region_chose"] for s in shots})}}
               if "region" in names else {})}


def _vs(shots, a, b):
    d = np.array([s["variants"][a]["held_out_psnr"] - s["variants"][b]["held_out_psnr"] for s in shots])
    return {"mean": round(float(d.mean()), 3), "wins": int((d > 0.05).sum()), "losses": int((d < -0.05).sum()),
            "ties": int((np.abs(d) <= 0.05).sum()), "worst": round(float(d.min()), 3), "best": round(float(d.max()), 3)}


def picture(shot, path):
    """reference | uncorrected | agent | error x4 before | error x4 after, for the held-out view the agent changed most."""
    import cv2
    a, b = shot["variants"]["none"]["_renders"], shot["variants"]["agent"]["_renders"]
    name = max(a, key=lambda n: abs((shot["variants"]["agent"]["held_out"][n]["psnr"] or 0)
                                    - (shot["variants"]["none"]["held_out"][n]["psnr"] or 0)))
    gt, r0, m0, seen = a[name]
    _, r1, m1, _ = b[name]

    def err(r, m):
        e = np.abs(r.astype(np.int16) - gt.astype(np.int16)).astype(np.float32) * 4
        e[~(m & seen)] = 0
        return np.clip(e, 0, 255).astype(np.uint8)
    row = np.concatenate([gt, r0, r1, err(r0, m0), err(r1, m1)], 1)
    lab = np.zeros((22, row.shape[1], 3), np.uint8)
    p0 = shot["variants"]["none"]["held_out"][name]["psnr"]
    p1 = shot["variants"]["agent"]["held_out"][name]["psnr"]
    for i, t in enumerate(["truth (" + name + ")", f"uncorrected {p0} dB", f"agent: {shot['agent_chose']} {p1} dB",
                           "error x4 before", "error x4 after"]):
        cv2.putText(lab, t, (i * W + 4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
    img = np.concatenate([lab, row], 0)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    return name


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["soft", "soft-hard", "oracle"])
    ap.add_argument("--region", action="store_true", help="also run the per-region agent (variant 'region')")
    ap.add_argument("--shots", type=int, default=12, help="4 standard shots plus N-4 extra ones")
    ap.add_argument("--out", default=None)
    ap.add_argument("--pictures", default=None, help="folder for before/after pictures")
    ap.add_argument("--fresh", type=int, default=None, metavar="SEED",
                    help="only new shots drawn with this generator seed (none of the shots the agent was designed on)")
    a = ap.parse_args(argv)
    global REGION
    REGION = a.region
    cfg = AgentConfig()
    if a.fresh is not None:
        shot_list = [(1000 + a.fresh * 100 + i, e, t) for i, (_, e, t) in enumerate(extra_shots(a.shots + 8, a.fresh))]
    else:
        shot_list = list(SHOTS) + extra_shots(max(0, a.shots - len(SHOTS)) + 6)
    result = {"fresh_seed": a.fresh, "agent_config": {k: v for k, v in cfg.__dict__.items() if k != "probes"},
              "probes": [p[0] for p in cfg.probes], "simulated": True, "runs": []}
    for model in a.models:
        shots = []
        for seed, eye, target in shot_list:
            if len(shots) >= a.shots:
                break
            sh = run_shot(seed, eye, target, model, cfg, keep_renders=bool(a.pictures))
            if not sh:
                continue
            if a.pictures and sh["agent_chose"] != "none":
                sh["picture"] = str(Path(a.pictures) / f"{model}_seed{seed}.png")
                sh["picture_view"] = picture(sh, sh["picture"])
            for v in sh["variants"].values():
                v.pop("_renders", None)
            sh.pop("_ctx", None)
            shots.append(sh)
            print(model, seed, "agent:", sh["agent_chose"], "region:", sh.get("region_chose"), "oracle pick:", sh["oracle_pick"],
                  {k: v["held_out_psnr"] for k, v in sh["variants"].items()}, flush=True)
        summ = summarise(shots, model)
        print(json.dumps(summ), flush=True)
        result["runs"].append({"summary": summ, "shots": shots})
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(result, indent=1, default=float))


if __name__ == "__main__":
    main()
