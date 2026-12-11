"""Before/after picture of one video-suite scenario under two pipeline settings. Written by Claude Duet.

Reconstructs the scenario twice and writes one PNG: per row a held-out camera, with the input frame, what the
scene really looks like there, the two worlds rendered from that camera, and each world's depth error (black =
exact, white = 25 % off or more; grey = no depth). Also writes the two worlds' metrics as JSON.

    python -I benchmarks/compare_video.py hud --before overlay_depth=0 --after lens_check=1 --out compare/hud.png
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _prep(spec: str):
    from orbis.pipelines.video_prep import VideoPrep
    kw = {}
    for part in filter(None, spec.split(",")):
        k, v = part.split("=")
        kw[k.strip()] = bool(int(v))
    return VideoPrep(**kw)


def _label(img, text):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 22), (0, 0, 0), -1)
    cv2.putText(out, text, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def _err_img(world, view_id, gt, s):
    v = world.view(view_id)
    m = np.isfinite(gt) & v.valid & np.isfinite(v.depth)
    e = np.zeros(gt.shape)
    e[m] = np.abs(v.depth[m] * s - gt[m]) / gt[m]
    img = np.full(gt.shape + (3,), 90, np.uint8)
    g = (np.clip(e / 0.25, 0, 1) * 255).astype(np.uint8)
    img[m] = cv2.applyColorMap(g[m].reshape(-1, 1), cv2.COLORMAP_INFERNO).reshape(-1, 3)[:, ::-1]
    return img, float(e[m].mean()) if m.any() else float("nan")


def main(argv=None):
    from benchmarks.run_video_suite import _models_and_settings
    from benchmarks.video_metrics import reconstruction_metrics
    from benchmarks.video_scenarios import build
    from orbis.pipelines.video import video_to_world
    from orbis.geometry.raster import render_gaussians

    ap = argparse.ArgumentParser()
    ap.add_argument("scenario")
    ap.add_argument("--before", default="", help="VideoPrep fields, e.g. overlay_depth=0")
    ap.add_argument("--after", default="", help="VideoPrep fields, e.g. lens_check=1")
    ap.add_argument("--rows", type=int, default=2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    models, settings = _models_and_settings()
    sc = build(a.scenario, n=24)
    worlds, metrics = [], []
    for spec in (a.before, a.after):
        w = video_to_world(f"suite:{a.scenario}", models, settings, frames=sc.frames, prep=_prep(spec), log=lambda *x: None)
        m = reconstruction_metrics(w, sc.cams, sc.depths)
        m["lens_check"] = (w.meta.get("video_prep") or {}).get("lens_check")
        worlds.append(w)
        metrics.append(m)
    hold = [i for i in worlds[0].meta.get("holdout_views", []) if i in worlds[1].meta.get("holdout_views", [])]
    hold = hold[:a.rows] or [worlds[0].views[len(worlds[0].views) // 2].id]
    rows = []
    for vid in hold:
        tiles = [_label(sc.frames[vid], f"input frame {vid}"), _label(sc.reference[vid], "true view")]
        errs = []
        for name, w in (("before", worlds[0]), ("after", worlds[1])):
            s = metrics[0 if w is worlds[0] else 1]["sim3_scale"]
            rgb = render_gaussians(w.gaussians, w.view(vid).camera)[0]
            tiles.append(_label((np.clip(np.asarray(rgb), 0, 1) * 255).astype(np.uint8), f"{name}: world render"))
            e, mean = _err_img(w, vid, sc.depths[vid], s)
            errs.append(_label(e, f"{name}: depth error {mean * 100:.1f}%"))
        rows.append(np.concatenate(tiles + errs, 1))
    panel = np.concatenate(rows, 0)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), panel[..., ::-1])
    keys = ("pose_ate_rmse_m", "sim3_scale", "depth_absrel", "depth_delta1", "fscore@10cm", "chamfer_acc_m", "lens_check")
    rep = {"scenario": a.scenario, "before": a.before, "after": a.after,
           "metrics_before": {k: metrics[0].get(k) for k in keys}, "metrics_after": {k: metrics[1].get(k) for k in keys},
           "rows": hold}
    out.with_suffix(".json").write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps(rep, default=str))


if __name__ == "__main__":
    main()
