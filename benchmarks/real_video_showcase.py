"""Before/after explorable worlds from a real video, with a fly-through recording (Duet, second account).

Builds two worlds from the same real video frames (TUM RGB-D, CC BY 4.0) with Depth Anything V2 Small:

* before: the settings as they were this morning (one depth scale per frame, no SfM depth field, edge band kept,
  no colour blending);
* after: today's defaults (disparity scale and shift per frame, SfM depth field, edge band dropped, colour blending).

Each world is exported with ``export_all`` (splats .ply/.splat, textured .glb, web viewer) so it can be explored, and
a fly-through video is rendered: for each held-out real frame (a frame neither world was built from) the real photo,
the before world and the after world from that frame's SfM camera, then a slow sideways move to show parallax.

    python -I benchmarks/real_video_showcase.py DATA/rgbd_dataset_freiburg3_long_office_household OUT_DIR --seconds 20
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import orbis.pipelines.video as video  # noqa: E402
from benchmarks.tum_rgbd import load_tum  # noqa: E402
from orbis.camera import Camera  # noqa: E402
from orbis.config import Config  # noqa: E402
from orbis.export.exporters import export_all  # noqa: E402
from orbis.geometry.raster import render_gaussians  # noqa: E402
from orbis.pipelines.video_prep import VideoPrep  # noqa: E402
from orbis.render.refine import score_views  # noqa: E402

BEFORE = {"video_relative_affine": False, "video_depth_field": False, "video_depth_edges": "off",
          "video_colour_blend": False}


def build(clip, frames, models, overrides):
    s = Config().settings
    for k, v in overrides.items():
        setattr(s, k, v)
    t = time.time()
    w = video.video_to_world(f"tum:{clip.name}", models, s, max_frames=frames, frames=clip.frames, prep=VideoPrep(),
                             log=lambda *x: None)
    return w, round(time.time() - t, 1)


def _u8(x):
    return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)


def _tag(img, text):
    im = img.copy()
    cv2.rectangle(im, (0, 0), (im.shape[1], 22), (0, 0, 0), -1)
    cv2.putText(im, text, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return im


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("sequence")
    ap.add_argument("out")
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--frames", type=int, default=24)
    ap.add_argument("--start", type=float, default=0.0)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    clip = load_tum(a.sequence, n=a.frames * 4, seconds=a.seconds, start=a.start, width=480)
    from benchmarks.run_video_suite import _models_and_settings
    models = _models_and_settings()[0]
    real_sfm, cache = video.run_sfm, {}

    def cached_sfm(fr, work, *args, **kw):  # both worlds share one SfM run, so they differ only in the settings
        key = (len(fr), kw.get("focal"))
        if key not in cache:
            cache[key] = real_sfm(fr, work, *args, **kw)
        return copy.deepcopy(cache[key])

    video.run_sfm = cached_sfm
    worlds = {"before": build(clip, a.frames, models, BEFORE), "after": build(clip, a.frames, models, {})}
    video.run_sfm = real_sfm
    report = {"clip": clip.name, "source": "TUM RGB-D, CC BY 4.0", "depth_model": "depth-anything-v2-small"}
    for name, (w, sec) in worlds.items():
        hold = [w.view(v) for v in w.meta.get("holdout_views", [])]
        report[name] = {"seconds": sec, "splats": len(w.gaussians), "holdout": score_views(w.gaussians, hold)}
        export_all(w, out / f"world_{name}", formats=("ply", "splat", "glb", "camera", "viewer"))
        print(name, report[name], flush=True)
    # fly-through: held-out views of the after world (same SfM, same ids in both worlds)
    wb, wa = worlds["before"][0], worlds["after"][0]
    hold_ids = [v for v in wa.meta.get("holdout_views", []) if v in {x.id for x in wb.views}]
    vw = None
    for vid in hold_ids:
        va, vb = wa.view(vid), wb.view(vid)
        for k in range(24):
            # sideways sweep of +-0.15 x the scene's median depth, with a little turn, around the held-out camera
            off = np.sin(2 * np.pi * k / 24)
            med = float(np.median(va.depth[np.isfinite(va.depth)])) if np.isfinite(va.depth).any() else 1.0
            tiles = [_tag(va.image, f"real photo, frame not used (view {vid})")]
            for name, v in (("before", vb), ("after", va)):
                c2w = v.camera.c2w.copy()
                R = cv2.Rodrigues(np.array([0.0, np.radians(6) * off, 0.0]))[0]
                c2w[:3, :3] = c2w[:3, :3] @ R
                c2w[:3, 3] = c2w[:3, 3] + c2w[:3, 0] * 0.15 * med * off
                w = wb if name == "before" else wa
                rgb, _, _ = render_gaussians(w.gaussians, Camera(v.camera.K, c2w, v.camera.width, v.camera.height))
                tiles.append(_tag(_u8(rgb), f"{name}" + (" (moving)" if k else "")))
            frame = cv2.cvtColor(np.concatenate(tiles, 1), cv2.COLOR_RGB2BGR)
            if vw is None:
                vw = cv2.VideoWriter(str(out / "flythrough_before_after.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 12,
                                     (frame.shape[1], frame.shape[0]))
            vw.write(frame)
            if k == 0:
                cv2.imwrite(str(out / f"heldout_{vid}_real_before_after.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if vw is not None:
        vw.release()
    (out / "report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
