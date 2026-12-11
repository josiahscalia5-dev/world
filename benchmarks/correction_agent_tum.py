"""Correction agents on real photos: TUM RGB-D frames, scored from real held-out camera positions (Duet, second account).

Each source frame is a real Kinect colour photo. Depth Anything V2 Small (Apache-2.0) predicts its depth; the
relative prediction is fitted to the frame's Kinect depth by scale and shift in disparity (as
``benchmarks/image_accuracy.RealGeometry`` does), so the run measures shape, not scale. The photo is lifted into a
world six ways (none, snap, flatten, snap+flatten, the whole-photo agent, the per-region agent) and every world is
rendered from the true cameras of nearby frames that were **not** used: real photos taken a fraction of a second
earlier or later from a different position. Scores, on pixels the source frame also saw (true depth decides):

* held-out PSNR against the real frame (real exposure and blur differences make absolute numbers lower than on
  synthetic rooms; the comparison between variants on the same pixels is what counts);
* held-out depth AbsRel against that frame's Kinect depth.

TUM RGB-D: Sturm et al., IROS 2012, https://cvg.cit.tum.de/data/datasets/rgbd-dataset, CC BY 4.0.

    python -I benchmarks/correction_agent_tum.py DATA/rgbd_dataset_freiburg1_desk DATA/rgbd_dataset_freiburg1_room \\
        --sources 6 --out results/correction_agent_tum.json --pictures DIR
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.image_accuracy import _absrel, _psnr, seen_mask  # noqa: E402
from benchmarks.tum_rgbd import load_tum  # noqa: E402
from orbis.agents.image_correction import CorrectingModels  # noqa: E402
from orbis.agents.region_correction import RegionCorrectingModels  # noqa: E402
from orbis.camera import Camera  # noqa: E402
from orbis.geometry.raster import render_mesh  # noqa: E402
from orbis.models.backends import GeometryResult  # noqa: E402
from orbis.pipelines.core import Settings, image_to_world_view  # noqa: E402
from orbis.world import World  # noqa: E402

FIXED = {"none": (False, False), "snap": (True, False), "flatten": (False, True), "snap+flatten": (True, True)}
_MM = {}


def predict(photo, cam, kinect):
    """Depth Anything V2 Small on the photo, fitted to the Kinect depth (scale + shift in disparity)."""
    if "m" not in _MM:
        from orbis.models.manager import ModelManager
        from orbis.registry import LicensePolicy
        _MM["m"] = ModelManager(LicensePolicy(), "cpu", 10.0, {"geometry": "depth-anything-v2-small"}).get("geometry")
    r = _MM["m"](photo, fov_x=cam.fov_x, resolution_level=7)
    d = np.where(r.valid, r.depth, np.inf)
    fit = r.valid & np.isfinite(kinect) & (kinect > 0.2) & (kinect < 6.0)
    if not r.metric:
        inv = 1.0 / np.maximum(d, 1e-6)
        A = np.stack([inv[fit], np.ones(fit.sum())], 1)
        sc, sh = np.linalg.lstsq(A, 1.0 / kinect[fit], rcond=None)[0]
        d = 1.0 / np.maximum(sc * inv + sh, 1e-6)
    else:
        d = d * float(np.median(kinect[fit] / d[fit]))
    valid = r.valid & np.isfinite(d) & (d > 0.05) & (d < 20)
    return GeometryResult(np.where(valid, d, np.inf).astype(np.float32), valid, cam.K, None, True)


class _Fixed:
    def __init__(self, r):
        self.r = r

    def get(self, task):
        return self

    def __call__(self, image, fov_x=None, resolution_level=7):
        return self.r


def score(world, v, src_cam, src_kinect, held):
    to_src = np.linalg.inv(src_cam.c2w)
    mesh = world.mesh
    out, renders = {}, {}
    for j, (img, cam, kd) in held.items():
        wcam = Camera(cam.K, to_src @ cam.c2w, cam.width, cam.height)
        rgb, d, m, _ = render_mesh(mesh.verts, mesh.faces, mesh.colors, wcam)
        r8 = (np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)
        seen = seen_mask(src_cam, src_kinect, cam, kd, rel=0.05)
        both = m & seen
        out[j] = {"psnr": _psnr(r8, img, both), "coverage": round(float(both.sum()) / max(int(seen.sum()), 1), 4),
                  "depth_absrel": _absrel(d, kd, both)}
        renders[j] = (r8, both)
    res = {"held_out": out}
    for k in ("psnr", "coverage", "depth_absrel"):
        vals = [x[k] for x in out.values() if x[k] is not None]
        res["held_out_" + k] = round(float(np.mean(vals)), 4) if vals else None
    return res, renders


def run_source(clip, i, gaps, pictures=None):
    photo, cam, kin = clip.frames[i], clip.cams[i], clip.depths[i]
    held = {j: (clip.frames[j], clip.cams[j], clip.depths[j]) for j in (i + g for g in gaps) if 0 <= j < len(clip.frames)}
    t0 = time.time()
    geo = predict(photo, cam, kin)
    t_model = time.time() - t0
    out = {"frame": i, "held_out_frames": sorted(held), "model_seconds": round(t_model, 2),
           "baseline_m": [round(float(np.linalg.norm(cam.center - clip.cams[j].center)), 3) for j in sorted(held)],
           "source_depth_absrel_vs_kinect": _absrel(geo.depth, kin, geo.valid & np.isfinite(kin)), "variants": {}}
    rend = {}
    for name, (snap, flat) in FIXED.items():
        w = World({"mode": "agent_tum"})
        t0 = time.time()
        v = image_to_world_view(w, photo, _Fixed(geo), Settings(depth_edge_snap=snap, depth_plane_flatten=flat))
        r, rend[name] = score(w, v, cam, kin, held)
        r["seconds"] = round(time.time() - t0, 2)
        out["variants"][name] = r
    s = Settings()
    for name, wrap in (("agent", CorrectingModels), ("region", RegionCorrectingModels)):
        cm = wrap(_Fixed(geo), s)
        w = World({"mode": "agent_tum"})
        t0 = time.time()
        v = image_to_world_view(w, photo, cm, s)
        r, rend[name] = score(w, v, cam, kin, held)
        r["seconds"] = round(time.time() - t0, 2)
        r["report"] = cm.reports[0]
        out["variants"][name] = r
        out[name + "_chose"] = cm.reports[0]["chosen"]
    if pictures:
        _picture(clip, i, held, rend, out, Path(pictures) / f"{clip.name}_f{i}.png")
    return out


def _picture(clip, i, held, rend, out, path):
    import cv2
    j = max(held, key=lambda k: abs((out["variants"]["region"]["held_out"][k]["psnr"] or 0)
                                    - (out["variants"]["none"]["held_out"][k]["psnr"] or 0)))
    real = held[j][0]
    tiles = [(clip.frames[i], f"source photo (frame {i})"), (real, f"real view (frame {j}, not used)")]
    for n in ("none", "agent", "region"):
        r8, both = rend[n][j]
        t = r8.copy()
        t[~rend[n][j][1]] = (t[~rend[n][j][1]] * 0.35).astype(np.uint8)
        tiles.append((t, f"{n}: {out['variants'][n]['held_out'][j]['psnr']} dB"))
    row = []
    for img, text in tiles:
        im = img.copy()
        cv2.rectangle(im, (0, 0), (im.shape[1], 20), (0, 0, 0), -1)
        cv2.putText(im, text, (5, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        row.append(im)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(np.concatenate(row, 1), cv2.COLOR_RGB2BGR))


def summarise(rows):
    names = list(FIXED) + ["agent", "region"]
    mean = {n: {k: round(float(np.mean([r["variants"][n][k] for r in rows if r["variants"][n][k] is not None])), 4)
                for k in ("held_out_psnr", "held_out_depth_absrel", "held_out_coverage")} for n in names}

    def vs(a, b):
        d = np.array([r["variants"][a]["held_out_psnr"] - r["variants"][b]["held_out_psnr"] for r in rows])
        return {"mean": round(float(d.mean()), 3), "wins": int((d > 0.05).sum()), "losses": int((d < -0.05).sum()),
                "ties": int((np.abs(d) <= 0.05).sum()), "worst": round(float(d.min()), 3)}
    return {"sources": len(rows), "mean": mean, "agent_vs_none_db": vs("agent", "none"),
            "region_vs_none_db": vs("region", "none"), "region_vs_agent_db": vs("region", "agent"),
            "seconds_mean": {n: round(float(np.mean([r["variants"][n]["seconds"] for r in rows])), 2) for n in names},
            "model_seconds_mean": round(float(np.mean([r["model_seconds"] for r in rows])), 2)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("sequences", nargs="+")
    ap.add_argument("--sources", type=int, default=6, help="source frames per sequence")
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--frames", type=int, default=100, help="frames loaded per sequence (spread over --seconds)")
    ap.add_argument("--gaps", type=int, nargs="+", default=[-3, 3, 6], help="held-out frames relative to the source")
    ap.add_argument("--out", default=None)
    ap.add_argument("--pictures", default=None)
    a = ap.parse_args(argv)
    result = {"label": "real photos (TUM RGB-D, CC BY 4.0), Depth Anything V2 Small fitted to Kinect depth",
              "args": vars(a), "sequences": {}}
    allrows = []
    for seq in a.sequences:
        clip = load_tum(seq, n=a.frames, seconds=a.seconds)
        n = len(clip.frames)
        idx = np.linspace(3, n - 7, a.sources).round().astype(int)
        rows = []
        for i in idx:
            row = run_source(clip, int(i), a.gaps, a.pictures)
            rows.append(row)
            print(clip.name, i, "agent:", row["agent_chose"], "region:", row["region_chose"],
                  {k: v["held_out_psnr"] for k, v in row["variants"].items()}, flush=True)
        result["sequences"][clip.name] = {"notes": clip.notes, "rows": rows, "summary": summarise(rows)}
        allrows += rows
        print(json.dumps({clip.name: result["sequences"][clip.name]["summary"]}), flush=True)
    result["summary"] = summarise(allrows)
    print(json.dumps({"all": result["summary"]}), flush=True)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
