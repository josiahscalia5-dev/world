"""Picture quality on real footage (TUM RGB-D): default vs colour blending vs blending + splat refinement.

Claude Duet, round 5. Usage:
    python -I benchmarks/tum_picture_quality.py <extracted TUM sequence> --depth kinect \
        --out results/tum/picture_quality_fr1_xyz.json --picture /mnt/project-files/orbis-engine/compare/tum_fr1_xyz.png

What is real: the photos (handheld Kinect RGB, 30 fps, motion blur and auto exposure), the camera tracking (real
COLMAP on those photos, shared by all variants so they differ only in colour and splats), the true camera path and
depth used to score, and every pipeline step. ``--depth kinect`` gives the pipeline the Kinect depth of each frame
in place of a depth model (holes where the sensor had no reading), so the test isolates picture quality; ``--depth
model`` uses the engine's own geometry model instead.

Scores per variant:
- held-out frames: frames the reconstruction was not built from, at the poses SfM estimated for them (no alignment
  error), PSNR and SSIM against the real photo;
- novel views: real frames that no run used, rendered from the *true* camera after a Sim(3) alignment (PSNR, and
  depth error against the Kinect depth, which must not get worse).
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import orbis.pipelines.video as video  # noqa: E402
from benchmarks.tum_rgbd import _label, _render_eval, align_with_orientations, load_tum  # noqa: E402
from benchmarks.video_metrics import reconstruction_metrics  # noqa: E402
from orbis.config import Config  # noqa: E402
from orbis.geometry.raster import render_gaussians  # noqa: E402
from orbis.pipelines.video_prep import VideoPrep  # noqa: E402
from orbis.render.refine import RefineConfig, refine_splats, score_views  # noqa: E402


class KinectDepth:
    def __init__(self, frames, depths):
        self.stack = np.stack([f.astype(np.float32) for f in frames])
        self.depths = depths

    def geometry(self, frame, fov_x=None, resolution_level=None):
        (H, W), (h, w) = self.stack.shape[1:3], frame.shape[:2]
        t, l = (H - h) // 2, (W - w) // 2
        i = int(np.argmin(np.abs(self.stack[:, t:t + h, l:l + w] - frame.astype(np.float32)).mean(axis=(1, 2, 3))))
        d = self.depths[i][t:t + h, l:l + w].astype(np.float32)
        ok = np.isfinite(d) & (d > 0)
        return SimpleNamespace(depth=np.where(ok, d, np.inf).astype(np.float32), valid=ok)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sequence")
    ap.add_argument("--frames", type=int, default=24)
    ap.add_argument("--candidates", type=int, default=4)
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--width", type=int, default=480)
    ap.add_argument("--depth", default="kinect", choices=["kinect", "model"])
    ap.add_argument("--refine", type=int, default=300)
    ap.add_argument("--refine-means", type=float, default=0.0, help="position learning rate (0 = fixed)")
    ap.add_argument("--n-eval", type=int, default=8)
    ap.add_argument("--out", required=True)
    ap.add_argument("--picture", default=None)
    ap.add_argument("--set", nargs="*", default=[], help="Settings overrides key=value for every variant")
    ap.add_argument("--depth-field", action="store_true", help="video_to_world(depth_field=True)")
    a = ap.parse_args(argv)
    clip = load_tum(a.sequence, n=a.frames * a.candidates, seconds=a.seconds, start=a.start, width=a.width)
    if a.depth == "kinect":
        kd = KinectDepth(clip.frames, clip.depths)
        models = SimpleNamespace(get=lambda _n: kd.geometry)
    else:
        from benchmarks.run_video_suite import _models_and_settings
        models = _models_and_settings()[0]
    real_sfm, cache = video.run_sfm, {}

    def cached_sfm(fr, work, *args, **kw):
        key = (len(fr), kw.get("focal"), tuple(int(f[::37, ::41].sum()) for f in fr))
        if key not in cache:
            cache[key] = real_sfm(fr, work, *args, **kw)
        return copy.deepcopy(cache[key])

    video.run_sfm = cached_sfm
    rep = {"clip": clip.name, "notes": clip.notes, "depth_input": a.depth,
           "label": "real footage (TUM RGB-D, CC BY 4.0); real COLMAP tracking shared by all variants", "variants": {}}
    worlds = {}
    for name, blend in (("default", False), ("blend", True)):
        s = Config().settings
        s.video_colour_blend = blend
        for kv in a.set:
            k, v = kv.split("=", 1)
            cur = getattr(s, k)
            setattr(s, k, (v.lower() in ("1", "true", "yes")) if isinstance(cur, bool) else type(cur)(v))
        t0 = time.time()
        w = video.video_to_world(f"tum:{clip.name}", models, s, max_frames=a.frames, frames=clip.frames,
                                 prep=VideoPrep(), log=lambda *x: None, depth_field=a.depth_field)
        worlds[name] = (w, round(time.time() - t0, 1))
        print(f"[tum-pq] {name}: {len(w.gaussians)} splats in {worlds[name][1]} s", flush=True)
    video.run_sfm = real_sfm
    wb = worlds["blend"][0]
    cap = [v for v in wb.views if v.kind == "captured"]
    hold = [wb.view(v) for v in wb.meta.get("holdout_views", [])]
    if a.refine:
        t0 = time.time()
        g2, rr = refine_splats(wb.gaussians, cap, hold, RefineConfig(iters=a.refine, scale=0.5, lr_mean=a.refine_means),
                               log=lambda m: print(m, flush=True))
        w2 = copy.copy(wb)
        w2.gaussians = g2
        worlds["blend+refine"] = (w2, round(time.time() - t0, 1))
        rep["refine"] = {k: rr[k] for k in ("kept", "reason", "iters_run", "loss_first", "loss_last", "seconds",
                                            "mean_shift_m") if k in rr}
    # novel views: real frames no variant used (all variants share the same input frames and SfM). A view's image
    # may be exposure-adjusted by video prep, so it is matched to its source frame by nearest content.
    small = np.stack([f[::8, ::8].astype(np.float32) for f in clip.frames])

    def src_index(img):
        im = np.asarray(img)[::8, ::8].astype(np.float32)
        if im.shape != small.shape[1:]:
            return None
        d = np.abs(small - im).mean(axis=(1, 2, 3))
        return int(np.argmin(d))

    ids_used = {src_index(v.image) for v in wb.views} - {None}
    lo, hi = (min(ids_used), max(ids_used)) if ids_used else (0, len(clip.frames) - 1)
    free = [i for i in range(lo, hi + 1) if i not in ids_used]
    evals = [free[int(round(k))] for k in np.linspace(0, len(free) - 1, min(a.n_eval, len(free)))] if free else []
    for name, (w, sec) in worlds.items():
        r = {"seconds": sec, "splats": len(w.gaussians), "colour_blend": w.meta.get("colour_blend")}
        r["holdout"] = score_views(w.gaussians, [w.view(v) for v in w.meta.get("holdout_views", [])])
        if evals and ids_used:
            # align on the views whose source frame is known
            pairs = [(v.id, src_index(v.image)) for v in w.views]
            pairs = [(vid, k) for vid, k in pairs if k is not None]
            from benchmarks.tum_rgbd import _subclip
            sub = _subclip(clip, [k for _, k in sorted(pairs)])
            remap = {vid: j for j, (vid, _) in enumerate(sorted(pairs))}
            w_al = copy.copy(w)
            w_al.views = [copy.copy(v) for v in w.views if v.id in remap]
            for v in w_al.views:
                v.id = remap[v.id]
            sim3 = align_with_orientations(w_al, sub.cams, [v.id for v in w_al.views])
            res = [_render_eval(w, sim3, clip.cams[i], clip.frames[i], clip.depths[i]) for i in evals]
            errs = np.concatenate([x[1][np.isfinite(x[1])] for x in res])
            r["novel_view"] = {"views": len(res), "psnr_db": round(float(np.mean([x[2] for x in res])), 2),
                               "depth_median_rel_err": round(float(np.median(errs)), 4),
                               "depth_within_10pct": round(float(np.mean(errs < 0.10)), 4),
                               "coverage": round(float(np.mean([x[3] for x in res])), 4)}
            try:
                m = reconstruction_metrics(w_al, sub.cams, sub.depths)
                r.update({k: m[k] for k in ("registered", "pose_ate_rmse_m", "depth_absrel", "fscore@10cm") if k in m})
            except Exception as e:
                r["metrics_error"] = str(e)[:200]
        rep["variants"][name] = r
        print(f"[tum-pq] {name}: holdout {r['holdout']} novel {r.get('novel_view')}", flush=True)
    rep["eval_frames"] = evals
    if a.picture and hold:
        last = "blend+refine" if "blend+refine" in worlds else "blend"
        rows = []
        for vid in [hold[0].id, hold[-1].id][: 2 if len(hold) > 1 else 1]:
            v = wb.view(vid)
            ref = np.asarray(v.image, np.float32) / 255.0
            r0 = render_gaussians(worlds["default"][0].gaussians, v.camera)[0]
            r1 = render_gaussians(worlds[last][0].gaussians, v.camera)[0]
            p = lambda x, y: 10 * np.log10(1 / max(float(np.mean((x - y) ** 2)), 1e-12))
            e = lambda x: np.repeat(np.clip(np.abs(x - ref).mean(2) * 4, 0, 1)[..., None], 3, 2)
            tiles = [_label((ref * 255).astype(np.uint8), "real photo (held out)"),
                     _label((np.clip(r0, 0, 1) * 255).astype(np.uint8), f"default {p(r0, ref):.1f} dB"),
                     _label((np.clip(r1, 0, 1) * 255).astype(np.uint8), f"{last} {p(r1, ref):.1f} dB"),
                     _label((e(r0) * 255).astype(np.uint8), "error default x4"),
                     _label((e(r1) * 255).astype(np.uint8), f"error {last} x4")]
            rows.append(np.concatenate(tiles, 1))
        Path(a.picture).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(a.picture, np.concatenate(rows, 0)[..., ::-1])
        rep["picture"] = a.picture
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps({k: {"holdout": v["holdout"], "novel": v.get("novel_view")} for k, v in rep["variants"].items()}, indent=1))


if __name__ == "__main__":
    main()
