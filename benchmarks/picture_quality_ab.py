"""Picture-quality A/B on the video suite: default vs multi-view colour blending vs blending + splat refinement.

Claude Duet, round 5. Usage:
    python -I benchmarks/picture_quality_ab.py --scenarios clean,exposure,blur_dup --noise 4 --depth soft \
        --out results/picture_quality_ab.json --pictures /mnt/project-files/orbis-engine/compare

What is real and what is simulated (stated in the JSON too):
- camera tracking is real COLMAP (pycolmap) on the scenario's frames; fusion, colour, refinement and scoring are
  the production code;
- the frames are the suite's ground-truth renders, optionally with added sensor noise (``--noise``, in 8-bit
  levels, per-pixel Gaussian, a fixed seed) so colour fusion has something to remove;
- depth is the scenario's true depth (``--depth oracle``) or true depth with monocular-style errors (``--depth
  soft``: inverse depth blurred 1.5 px, so object edges are soft, and a smooth per-frame scale error of about 3 %).
  No AI depth model is used (Hugging Face is not reachable from this session).

Scores, per variant: held-out PSNR and SSIM against the scene's *clean* reference frames (one colour gain for the
whole world, outside HUD/moving-object masks), held-out PSNR/SSIM against the held-out frames as captured, and
the geometry metrics of benchmarks/video_metrics.py (camera path error, depth AbsRel, F-score) to show the depth
accuracy is unchanged. Pictures: reference | before | after | error before | error after, for one held-out view.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
from skimage.metrics import structural_similarity  # noqa: E402

import orbis.pipelines.video as video  # noqa: E402
from benchmarks.video_metrics import reconstruction_metrics  # noqa: E402
from benchmarks.video_scenarios import SCENARIOS, build  # noqa: E402
from orbis.config import Config  # noqa: E402
from orbis.geometry.raster import render_gaussians  # noqa: E402
from orbis.pipelines.video_prep import VideoPrep  # noqa: E402
from orbis.render.refine import RefineConfig, refine_splats  # noqa: E402


class SimDepth:
    """Geometry model stand-in: the scenario's true depth for whichever frame it is shown, optionally with
    monocular-style errors. Frames are matched against the (noisy) input frames."""

    def __init__(self, sc, frames, mode="oracle", seed=0):
        self.sc, self.mode = sc, mode
        self.stack = np.stack([f.astype(np.float32) for f in frames])
        self.rng = np.random.default_rng(seed)

    def _crop(self, frame):
        (H, W), (h, w) = self.stack.shape[1:3], frame.shape[:2]
        return (H - h) // 2, (W - w) // 2, h, w

    def which(self, frame):
        t, l, h, w = self._crop(frame)
        return int(np.argmin(np.abs(self.stack[:, t:t + h, l:l + w] - frame.astype(np.float32)).mean(axis=(1, 2, 3))))

    def geometry(self, frame, fov_x=None, resolution_level=None):
        i = self.which(frame)
        t, l, h, w = self._crop(frame)
        d = self.sc.depths[i][t:t + h, l:l + w].astype(np.float32)
        ok = np.isfinite(d)
        if self.mode == "soft":
            inv = np.where(ok, 1.0 / np.where(ok, d, 1.0), 0.0).astype(np.float32)
            inv = cv2.GaussianBlur(inv, (0, 0), 1.5)
            rng = np.random.default_rng(1000 + i)
            yy, xx = np.mgrid[0:h, 0:w] / max(h, w)
            a, b, c = rng.normal(0, 0.03, 3)
            scale = 1.0 + a + b * (xx - 0.5) + c * (yy - 0.5)
            d = np.where(ok & (inv > 0), scale / np.maximum(inv, 1e-6), np.inf).astype(np.float32)
        return SimpleNamespace(depth=np.where(ok, d, np.inf).astype(np.float32), valid=ok)


def _score_ref(world, sc):
    """Held-out PSNR/SSIM against the clean reference frames (one least-squares gain per channel)."""
    ids = world.meta.get("holdout_views", [])
    rend, refs = [], []
    for vid in ids:
        v = world.view(vid)
        rend.append(np.asarray(render_gaussians(world.gaussians, v.camera)[0], np.float64))
        refs.append(sc.reference[vid].astype(np.float64) / 255.0)
    if not rend:
        return {}
    R = np.concatenate([r.reshape(-1, 3) for r in rend])
    G = np.concatenate([g.reshape(-1, 3) for g in refs])
    gain = (R * G).sum(0) / np.maximum((R * R).sum(0), 1e-12)
    ps, ss = [], []
    for r, g in zip(rend, refs):
        r2 = np.clip(r * gain, 0, 1)
        ps.append(10 * np.log10(1.0 / max(float(np.mean((r2 - g) ** 2)), 1e-12)))
        ss.append(structural_similarity(r2, g, channel_axis=2, data_range=1.0))
    return {"ref_psnr": round(float(np.mean(ps)), 3), "ref_ssim": round(float(np.mean(ss)), 4), "gain": gain.round(4).tolist()}


def _score_captured(world):
    from orbis.render.refine import score_views
    hold = [world.view(v) for v in world.meta.get("holdout_views", [])]
    return score_views(world.gaussians, hold) if hold else {}


def _picture(world_a, world_b, sc, path, labels=("before", "after")):
    ids = world_a.meta.get("holdout_views", [])
    if not ids:
        return None
    vid = ids[len(ids) // 2]
    ref = sc.reference[vid].astype(np.float32) / 255.0
    tiles = [ref]
    errs = []
    for w in (world_a, world_b):
        r = render_gaussians(w.gaussians, w.view(vid).camera)[0]
        tiles.append(np.clip(r, 0, 1))
        errs.append(np.abs(r - ref).mean(2))
    for e in errs:
        tiles.append(np.repeat(np.clip(e * 4, 0, 1)[..., None], 3, 2))  # error x4, white = wrong
    names = ["reference (clean)", labels[0], labels[1], f"error {labels[0]} x4", f"error {labels[1]} x4"]
    ims = []
    for t, n in zip(tiles, names):
        im = Image.fromarray((t * 255).astype(np.uint8))
        ImageDraw.Draw(im).rectangle([0, 0, 8 + 7 * len(n), 16], fill=(0, 0, 0))
        ImageDraw.Draw(im).text((4, 3), n, fill=(255, 255, 255))
        ims.append(im)
    W, H = ims[0].size
    sheet = Image.new("RGB", (W * len(ims), H))
    for k, im in enumerate(ims):
        sheet.paste(im, (k * W, 0))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)
    return str(path)


def run(name, n, noise, depth, refine_iters, pictures, log):
    sc = build(name, n=n)
    rng = np.random.default_rng(7)
    frames = [np.clip(f.astype(np.float32) + rng.normal(0, noise, f.shape), 0, 255).astype(np.uint8) if noise else f
              for f in sc.frames]
    out = {"scenario": name, "frames": n, "noise_levels": noise, "depth": depth}
    worlds = {}
    # COLMAP is not deterministic between runs, so every variant reuses the first run's camera solution: the
    # variants then differ only in what they change (colour, splats), never in camera tracking.
    real_sfm, cache = video.run_sfm, {}

    def cached_sfm(fr, work, *a, **kw):
        key = (len(fr), kw.get("focal"), tuple(int(f[::37, ::41].sum()) for f in fr))
        if key not in cache:
            cache[key] = real_sfm(fr, work, *a, **kw)
        import copy as _copy
        return _copy.deepcopy(cache[key])

    video.run_sfm = cached_sfm
    for variant, blend in (("default", False), ("blend", True)):
        s = Config().settings
        s.video_colour_blend = blend
        sim = SimDepth(sc, frames, depth)
        t0 = time.time()
        try:
            w = video.video_to_world(f"suite:{name}", SimpleNamespace(get=lambda _n: sim.geometry), s, max_frames=n,
                                     frames=frames, prep=VideoPrep(), log=lambda *a: None)
        except Exception as e:
            out[variant] = {"status": "failed", "error": f"{type(e).__name__}: {e}"}
            continue
        r = {"status": "ok", "seconds": round(time.time() - t0, 1), "gaussians": len(w.gaussians),
             "colour_blend": w.meta.get("colour_blend")}
        r.update(_score_ref(w, sc))
        r["captured_holdout"] = _score_captured(w)
        try:
            m = reconstruction_metrics(w, sc.cams, sc.depths)
            r.update({k: m[k] for k in ("registered", "pose_ate_rmse_m", "depth_absrel", "fscore@10cm") if k in m})
        except Exception as e:
            r["metrics_error"] = str(e)
        out[variant] = r
        worlds[variant] = w
        log(f"[ab] {name} {variant}: ref PSNR {r.get('ref_psnr')} SSIM {r.get('ref_ssim')} ({r['seconds']}s)")
    if refine_iters and "blend" in worlds:
        w = worlds["blend"]
        cap = [v for v in w.views if v.kind == "captured"]
        hold = [w.view(v) for v in w.meta.get("holdout_views", [])]
        t0 = time.time()
        g2, rep = refine_splats(w.gaussians, cap, hold, RefineConfig(iters=refine_iters, scale=0.5), log=None)
        import copy
        w2 = copy.copy(w)
        w2.gaussians = g2
        r = {"status": "ok", "seconds": round(time.time() - t0, 1), "refine": {k: rep[k] for k in
             ("kept", "reason", "iters_run", "loss_first", "loss_last", "holdout_before", "holdout_after") if k in rep}}
        r.update(_score_ref(w2, sc))
        try:
            m = reconstruction_metrics(w2, sc.cams, sc.depths)
            r.update({k: m[k] for k in ("registered", "pose_ate_rmse_m", "depth_absrel", "fscore@10cm") if k in m})
        except Exception as e:
            r["metrics_error"] = str(e)
        out["blend+refine"] = r
        worlds["blend+refine"] = w2
        log(f"[ab] {name} blend+refine: ref PSNR {r.get('ref_psnr')} SSIM {r.get('ref_ssim')} kept={rep['kept']} ({r['seconds']}s)")
    video.run_sfm = real_sfm
    if pictures and "default" in worlds:
        last = "blend+refine" if "blend+refine" in worlds else "blend" if "blend" in worlds else None
        if last:
            out["picture"] = _picture(worlds["default"], worlds[last], sc,
                                      Path(pictures) / f"{name}_{depth}_n{noise:g}_default_vs_{last.replace('+', '_')}.png",
                                      labels=("default", last))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenarios", default="clean,exposure,blur_dup")
    ap.add_argument("--frames", type=int, default=24)
    ap.add_argument("--noise", type=float, default=4.0, help="added sensor noise, std in 8-bit levels")
    ap.add_argument("--depth", default="soft", choices=["oracle", "soft"])
    ap.add_argument("--refine", type=int, default=300, help="refinement iterations (0 = skip)")
    ap.add_argument("--out", default="results/picture_quality_ab.json")
    ap.add_argument("--pictures", default=None)
    a = ap.parse_args(argv)
    names = [x.strip() for x in a.scenarios.split(",") if x.strip()]
    bad = [x for x in names if x not in SCENARIOS]
    if bad:
        ap.error(f"unknown scenarios {bad}")
    res = {"setup": {"tracking": "real COLMAP (pycolmap)", "depth": a.depth, "noise_levels": a.noise,
                     "frames": a.frames, "refine_iters": a.refine, "simulated": "frames are suite renders; depth "
                     "is true or simulated-monocular, no AI depth model"}, "scenarios": {}}
    path = Path(a.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    for nme in names:
        res["scenarios"][nme] = run(nme, a.frames, a.noise, a.depth, a.refine, a.pictures, print)
        path.write_text(json.dumps(res, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    print(json.dumps({k: {v: {m: r[v].get(m) for m in ("ref_psnr", "ref_ssim", "depth_absrel")}
                          for v in ("default", "blend", "blend+refine") if v in r} for k, r in res["scenarios"].items()}, indent=1))


if __name__ == "__main__":
    main()
