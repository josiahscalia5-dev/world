"""Before/after explorable worlds from single images, with exploration recordings (Duet, second account).

For each image (real photos or AI-generated cinematic scenes, e.g. DiffusionDB, CC0), build a world with Depth
Anything V2 Small twice: before = no estimated surroundings, after = today's defaults (estimated surroundings,
labelled as estimated). Both are exported (splats, textured .glb, web viewer) and explored along the same camera
path (turn left/right 25 degrees, then step forward and sideways). Each recording shows: before | after | after
with estimated parts tinted pink. "Empty" is the share of the view where the world shows nothing (black).

AI-made images have no ground truth for new views, so the only numbers here are coverage and how much of each view
is estimated, never a fidelity score.

    python -I benchmarks/photo_world_showcase.py OUT_DIR IMG [IMG ...]
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orbis.camera import Camera  # noqa: E402
from orbis.config import Config  # noqa: E402
from orbis.export.exporters import export_all  # noqa: E402
from orbis.geometry.raster import render_mesh  # noqa: E402
from orbis.pipelines.core import image_to_world_view  # noqa: E402
from orbis.world import LABEL_LAYER, World  # noqa: E402


def _scene_scale(depth):
    """Median depth of the solid scene, leaving out sky and far haze at the far cap, so a
    picture that is mostly sky does not walk the camera past every object in it."""
    d = depth[np.isfinite(depth) & (depth > 0)]
    solid = d[d < 0.9 * d.max()] if d.size else d
    return float(np.median(solid if solid.size > 0.05 * d.size else d))


def _path(med, n=48):
    """c2w offsets: turn left, turn right, then step forward with a sideways sway."""
    out = []
    for k in range(n):
        t = k / (n - 1)
        if t < 0.5:
            yaw, fwd, side = 25 * np.sin(2 * np.pi * t * 2), 0.0, 0.0
        else:
            u = (t - 0.5) * 2
            yaw, fwd, side = 8 * np.sin(2 * np.pi * u), 0.25 * med * u, 0.12 * med * np.sin(2 * np.pi * u)
        out.append((yaw, fwd, side))
    return out


def _cam(cam, yaw, fwd, side):
    c2w = cam.c2w.copy()
    R = cv2.Rodrigues(np.array([0.0, np.radians(yaw), 0.0]))[0]
    c2w[:3, :3] = c2w[:3, :3] @ R
    c2w[:3, 3] = c2w[:3, 3] + cam.c2w[:3, 0] * side + cam.forward * fwd
    return Camera(cam.K, c2w, cam.width, cam.height)


def _render(w, cam, tint=False):
    cols = w.mesh.colors
    if tint:
        cols = cols.copy()
        est = np.zeros(len(w.mesh.verts), bool)
        est[w.mesh.faces[w.mesh.face_label == LABEL_LAYER].ravel()] = True
        cols[est] = 0.55 * cols[est] + 0.45 * np.array([1.0, 0.3, 0.8], np.float32)
    rgb, _, m, _ = render_mesh(w.mesh.verts, w.mesh.faces, cols, cam)
    return (np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8), m


def _tag(img, text):
    im = img.copy()
    cv2.rectangle(im, (0, 0), (im.shape[1], 20), (0, 0, 0), -1)
    cv2.putText(im, text, (5, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return im


def main(out, images, size=512):
    from benchmarks.run_video_suite import _models_and_settings
    models = _models_and_settings()[0]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    report = []
    for p in images:
        img = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        s0 = size / max(img.shape[:2])
        img = cv2.resize(img, (round(img.shape[1] * s0) // 2 * 2, round(img.shape[0] * s0) // 2 * 2),
                         interpolation=cv2.INTER_AREA)
        name = Path(p).stem[:8]
        worlds, row = {}, {"image": Path(p).name}
        for tag, margin in (("before", 0.0), ("after", 0.25)):
            s = Config().settings
            s.estimated_margin = margin
            w = World({"mode": "photo_showcase"})
            t = time.time()
            image_to_world_view(w, img, models, s)
            row[tag] = {"seconds": round(time.time() - t, 2), "faces": w.mesh.n_faces,
                        "estimated_faces": int((w.mesh.face_label == LABEL_LAYER).sum())}
            export_all(w, out / name / f"world_{tag}", formats=("ply", "splat", "glb", "viewer"))
            worlds[tag] = w
        v = worlds["after"].views[0]
        med = _scene_scale(v.depth)
        vw, empty = None, {"before": [], "after": []}
        for k, (yaw, fwd, side) in enumerate(_path(med)):
            cam = _cam(v.camera, yaw, fwd, side)
            rb, mb = _render(worlds["before"], cam)
            ra, ma = _render(worlds["after"], cam)
            rt, _ = _render(worlds["after"], cam, tint=True)
            empty["before"].append(1 - mb.mean())
            empty["after"].append(1 - ma.mean())
            frame = np.concatenate([_tag(rb, "before"), _tag(ra, "after"), _tag(rt, "after, estimated in pink")], 1)
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            if vw is None:
                vw = cv2.VideoWriter(str(out / name / "explore_before_after.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                     12, (frame.shape[1], frame.shape[0]))
            vw.write(frame)
            if k in (6, 18, 40):
                cv2.imwrite(str(out / name / f"view{k:02d}_before_after_estimated.jpg"), frame,
                            [cv2.IMWRITE_JPEG_QUALITY, 88])
        vw.release()
        cv2.imwrite(str(out / name / "source.jpg"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        row["empty_share_on_path"] = {k: round(float(np.mean(x)), 3) for k, x in empty.items()}
        report.append(row)
        print(json.dumps(row), flush=True)
    (out / "report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
