"""Video-to-world suite: every ground-truth scenario through the real pipeline (VIDEO_ROADMAP V1).

Usage:  python -I benchmarks/run_video_suite.py --scenarios all --out results/video_suite.json [--prep] [--frames 24]

Per scenario: status "ok" or "failed" (a pipeline failure is recorded with its error text, never raised),
seconds, the reconstruction metrics of benchmarks/video_metrics.py, held-out-view PSNR (also against the
scene's reference frames, outside HUD and moving-object masks: holdout_ref_psnr) and two leak counts:
  hud_gaussians    splats whose source pixel lies in the scenario's HUD mask (the overlay baked into the world)
  ghost_gaussians  splats inside the moving object's swept volume (axis-aligned bounds of every position it
                   took), padded 5 cm on the sides and top. The bottom is not padded: the object stands 5 cm
                   above the floor, so a floor splat under its path is static scene, not a ghost.
The JSON file is rewritten after every scenario, so an interrupted run keeps the finished scenarios.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # importable as a script under `python -I`

import numpy as np  # noqa: E402

from benchmarks.video_metrics import align_to_gt, reconstruction_metrics  # noqa: E402
from benchmarks.video_scenarios import SCENARIOS, build  # noqa: E402
from orbis.geometry.raster import render_gaussians  # noqa: E402
from orbis.pipelines.video import video_to_world  # noqa: E402

GHOST_PAD_M = 0.05


def count_hud_gaussians(world, hud_masks) -> int:
    """Splats whose source pixel (view_id, pix) lies in that frame's HUD mask."""
    g = world.gaussians
    if not hud_masks or not len(g):
        return 0
    n = 0
    for vid in np.unique(g.view_id):
        if vid < 0 or vid >= len(hud_masks):
            continue
        mask = hud_masks[vid]
        pix = g.pix[(g.view_id == vid) & (g.pix >= 0)]
        cam = world.view(int(vid)).camera
        u, v = pix % cam.width, pix // cam.width
        if (cam.width, cam.height) != (mask.shape[1], mask.shape[0]):  # the pipeline resized the frame
            u = u * mask.shape[1] // cam.width
            v = v * mask.shape[0] // cam.height
        n += int(mask[v, u].sum())
    return n


def count_ghost_gaussians(world, cams, box_lo, box_size, pad: float = GHOST_PAD_M) -> int:
    """Splats inside the moving box's swept volume, in ground-truth coordinates (y down)."""
    g = world.gaussians
    if not box_lo or not len(g) or not world.views:
        return 0
    (s, R, t), _, _ = align_to_gt(world, cams, [v.id for v in world.views])
    P = g.means.astype(np.float64) * s @ R.T + t
    lo = np.min(np.asarray(box_lo, float), 0)
    hi = np.max(np.asarray(box_lo, float), 0) + np.asarray(box_size, float)
    lo_p, hi_p = lo - pad, hi + pad
    hi_p[1] = hi[1]  # y down: the bottom keeps the object's own floor clearance as its pad
    return int(np.all((P >= lo_p) & (P <= hi_p), 1).sum())


def holdout_reference_psnr(world, reference, masks: dict) -> float | None:
    """PSNR of the splat render at every held-out view against what the scene really looks like there (the
    scenario's reference frame: no HUD, flicker or blur), outside the HUD and moving-object masks, after one
    least-squares gain per colour channel for the whole world (a world's exposure has no absolute reference).
    Comparable between runs with and without frame preparation, unlike PSNR against the world's own frames."""
    ids = world.meta.get("holdout_views", [])
    if not ids or reference is None:
        return None
    rend, refs = [], []
    for vid in ids:
        v = world.view(vid)
        rgb = render_gaussians(world.gaussians, v.camera)[0]
        ref = reference[vid].astype(np.float64) / 255.0
        keep = np.ones(ref.shape[:2], bool)
        for key in ("hud", "dynamic"):
            if key in masks:
                keep &= ~masks[key][vid]
        rend.append(np.asarray(rgb, np.float64)[keep])
        refs.append(ref[keep])
    R, G = np.concatenate(rend), np.concatenate(refs)
    gain = (R * G).sum(0) / np.maximum((R * R).sum(0), 1e-12)
    mse = float(np.mean((np.clip(R * gain, 0, 1) - G) ** 2))
    return round(10 * np.log10(1.0 / max(mse, 1e-12)), 2)


def run_scenario(name: str, models, settings, prep=None, n: int = 24) -> dict:
    t0 = time.time()
    res = {"scenario": name, "frames": n}
    try:
        sc = build(name, n=n)
        kw = {} if prep is None else {"prep": prep}
        world = video_to_world(f"suite:{name}", models, settings, frames=sc.frames, **kw)
    except Exception as e:  # a pipeline failure is a result, not a crash of the suite
        return {**res, "status": "failed", "error": f"{type(e).__name__}: {e}", "seconds": round(time.time() - t0, 1)}
    res.update(status="ok", seconds=round(time.time() - t0, 1), notes=sc.notes)
    try:
        res.update(reconstruction_metrics(world, sc.cams, sc.depths))
        res["hud_gaussians"] = count_hud_gaussians(world, sc.masks.get("hud"))
        res["ghost_gaussians"] = count_ghost_gaussians(world, sc.cams, sc.notes.get("box_lo"), sc.notes.get("box_size"))
        res["gaussians"] = len(world.gaussians)
        res["mesh_faces"] = int(world.mesh.n_faces)
        from orbis.qc.metrics import evaluate
        qc = evaluate(world)
        res["holdout"] = {k: v for k, v in qc.get("holdout", {}).items() if k.endswith("_mean")}
        res["fidelity_psnr_mean"] = qc.get("fidelity", {}).get("psnr_mean")
        res["holdout_ref_psnr"] = holdout_reference_psnr(world, sc.reference, sc.masks)
        res["video_prep"] = world.meta.get("video_prep")
    except Exception as e:  # the world exists but a metric could not be computed: keep what we have
        res["metrics_error"] = f"{type(e).__name__}: {e}"
    return res


def _models_and_settings():
    from orbis.config import Config
    from orbis.orchestrator import Engine
    eng = Engine(Config())
    return eng.models, eng.cfg.settings


def _jsonable(o):
    return o.tolist() if hasattr(o, "tolist") else str(o)


def _summary(results: dict) -> str:
    cols = ("status", "registered", "pose_ate_rmse_m", "depth_absrel", "fscore@10cm", "holdout_ref_psnr",
            "hud_gaussians", "ghost_gaussians", "seconds")
    rows = [f"{'scenario':<14}" + "".join(f"{c:>17}" for c in cols)]
    for name, r in results.items():
        rows.append(f"{name:<14}" + "".join(f"{str(r.get(c, '-')):>17}" for c in cols))
    return "\n".join(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenarios", default="all", help="comma-separated scenario names, or 'all'")
    ap.add_argument("--out", default="results/video_suite.json")
    ap.add_argument("--frames", type=int, default=24)
    ap.add_argument("--prep", action="store_true", help="video preparation: keyframes, overlay masks, exposure")
    ap.add_argument("--lens-check", action="store_true", help="with --prep: focal-length check on every clip (Duet)")
    ap.add_argument("--no-lens-check", action="store_true", help="with --prep: no focal-length check (default: auto)")
    ap.add_argument("--no-overlay-depth", action="store_true", help="with --prep: let the depth model see overlays")
    a = ap.parse_args(argv)
    names = list(SCENARIOS) if a.scenarios == "all" else [x.strip() for x in a.scenarios.split(",") if x.strip()]
    unknown = [x for x in names if x not in SCENARIOS]
    if unknown:
        ap.error(f"unknown scenarios {unknown}; choose from {SCENARIOS}")
    models, settings = _models_and_settings()
    prep = None
    if a.prep:
        from orbis.pipelines.video import VideoPrep
        prep = VideoPrep(lens_check=True if a.lens_check else False if a.no_lens_check else None,
                         overlay_depth=not a.no_overlay_depth)
    lens = None if not a.prep else "on" if a.lens_check else "off" if a.no_lens_check else "auto"
    out = {"frames": a.frames, "prep": bool(a.prep), "lens_check": lens,
           "overlay_depth": bool(a.prep and not a.no_overlay_depth), "scenarios": {}}
    path = Path(a.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    for name in names:
        print(f"[suite] {name} ...", flush=True)
        r = run_scenario(name, models, settings, prep=prep, n=a.frames)
        out["scenarios"][name] = r
        path.write_text(json.dumps(out, indent=1, default=_jsonable))
        print(f"[suite] {name}: {r['status']} in {r.get('seconds')} s {r.get('error', '')}", flush=True)
    print(_summary(out["scenarios"]))


if __name__ == "__main__":
    main()
