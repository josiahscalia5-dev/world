"""Before/after pictures for the estimated surroundings of a single real photo (Duet, second account).

Lifts one TUM photo (CC BY 4.0) with fitted Depth Anything V2 Small depth, without and with the estimated
margin, and renders both from later real frames: real | before | after, with the estimated part tinted in a
third copy so it is clear which pixels are estimated.

    python -I benchmarks/estimated_margin_pictures.py DATA/rgbd_dataset_freiburg1_desk OUT_DIR
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.real_error_budget import lift, load_tum, predict  # noqa: E402
from orbis.camera import Camera  # noqa: E402
from orbis.geometry.raster import render_mesh  # noqa: E402
from orbis.pipelines.core import Settings  # noqa: E402
from orbis.world import LABEL_LAYER  # noqa: E402


def _render(w, cam, tint=False):
    cols = w.mesh.colors.copy()
    if tint:
        est = np.zeros(len(w.mesh.verts), bool)
        f = w.mesh.faces[(w.mesh.face_label == LABEL_LAYER)]
        est[f.ravel()] = True
        cols[est] = 0.55 * cols[est] + 0.45 * np.array([1.0, 0.3, 0.8], np.float32)
    rgb, _, m, _ = render_mesh(w.mesh.verts, w.mesh.faces, cols, cam)
    return (np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)


def main(seq, out, gaps=(10, 20, 30)):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    c = load_tum(seq, n=max(gaps) + 1, seconds=8)
    g = predict(c.frames[0], c.cams[0], c.depths[0])
    before = lift(c.frames[0], g, Settings(estimated_margin=0.0))
    after = lift(c.frames[0], g, Settings(estimated_margin=0.25))
    to_src = np.linalg.inv(c.cams[0].c2w)
    for k in [k for k in gaps if k < len(c.cams)]:
        cam = c.cams[k]
        wc = Camera(cam.K, to_src @ cam.c2w, cam.width, cam.height)
        row = [c.frames[k], _render(before, wc), _render(after, wc), _render(after, wc, tint=True)]
        im = np.concatenate(row, 1)
        name = f"{Path(seq).name.replace('rgbd_dataset_', '')}_gap{k}_real_before_after_estimated.jpg"
        cv2.imwrite(str(out / name), cv2.cvtColor(im, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(out / name)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
