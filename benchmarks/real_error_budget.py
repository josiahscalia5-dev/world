"""Where does the error on real photos come from? (Duet, second account.)

For real TUM RGB-D photos (CC BY 4.0), lift each photo into a world twice: with the true Kinect depth and with
Depth Anything V2 Small fitted to it. Render both from real unused frames and split the error:

* raw PSNR on pixels the source also saw;
* exposure-matched PSNR: the same after one gain and offset per colour channel is fitted between render and real
  frame (shows how much is brightness/white balance, not geometry);
* PSNR in an edge band (pixels within 3 px of a depth discontinuity in the real frame) and away from it
  (shows how much is torn or floating edges);
* hole share: pixels the source saw but the world rendered nothing at (tears).

    python -I benchmarks/real_error_budget.py DATA/rgbd_dataset_freiburg1_desk DATA/rgbd_dataset_freiburg1_room
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.correction_agent_tum import _Fixed, predict  # noqa: E402
from benchmarks.image_accuracy import _psnr, seen_mask  # noqa: E402
from benchmarks.tum_rgbd import load_tum  # noqa: E402
from orbis.camera import Camera  # noqa: E402
from orbis.geometry.raster import render_mesh  # noqa: E402
from orbis.models.backends import GeometryResult  # noqa: E402
from orbis.pipelines.core import Settings, image_to_world_view  # noqa: E402
from orbis.world import World  # noqa: E402


def match_exposure(render, real, mask):
    """Per-channel gain + offset fitted on `mask` (float images 0..255)."""
    out = render.astype(np.float64).copy()
    for c in range(3):
        x, y = out[..., c][mask], real[..., c][mask].astype(np.float64)
        A = np.stack([x, np.ones_like(x)], 1)
        g, o = np.linalg.lstsq(A, y, rcond=None)[0]
        out[..., c] = g * out[..., c] + o
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def edge_band(depth, rel=0.05, px=3):
    import cv2
    d = np.where(np.isfinite(depth), depth, 0).astype(np.float32)
    big = np.zeros(d.shape, bool)
    for ax in (0, 1):
        dd = np.abs(np.diff(d, axis=ax))
        ref = np.minimum(np.delete(d, -1, axis=ax), np.delete(d, 0, axis=ax))
        jump = dd > rel * np.maximum(ref, 1e-3)
        if ax == 0:
            big[:-1] |= jump
            big[1:] |= jump
        else:
            big[:, :-1] |= jump
            big[:, 1:] |= jump
    big |= ~np.isfinite(depth) | (depth <= 0)
    return cv2.dilate(big.astype(np.uint8), np.ones((2 * px + 1, 2 * px + 1), np.uint8)) > 0


def lift(photo, geo, s=None):
    w = World({"mode": "error_budget"})
    image_to_world_view(w, photo, _Fixed(geo), s or Settings())
    return w


def score(w, src_cam, src_kin, held):
    to_src = np.linalg.inv(src_cam.c2w)
    rows = []
    for img, cam, kd in held:
        wcam = Camera(cam.K, to_src @ cam.c2w, cam.width, cam.height)
        rgb, d, m, _ = render_mesh(w.mesh.verts, w.mesh.faces, w.mesh.colors, wcam)
        r8 = (np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)
        seen = seen_mask(src_cam, src_kin, cam, kd, rel=0.05)
        both = m & seen
        band = edge_band(kd)
        inner = np.zeros_like(m)
        inner[8:-8, 8:-8] = True
        em_all = match_exposure(r8, img, both)  # exposure fitted on seen pixels only, applied everywhere
        rows.append({"psnr": _psnr(r8, img, both),
                     "psnr_exposure_matched": _psnr(match_exposure(r8, img, both), img, both),
                     "psnr_edge_band": _psnr(r8, img, both & band), "psnr_interior": _psnr(r8, img, both & ~band),
                     "edge_band_share": round(float((both & band).sum()) / max(int(both.sum()), 1), 4),
                     "hole_share": round(float((seen & ~m).sum()) / max(int(seen.sum()), 1), 4),
                     # whole frame, unseen areas included (black where the world has nothing)
                     "psnr_full_frame_em": _psnr(em_all, img, inner),
                     "psnr_unseen_covered_em": _psnr(em_all, img, inner & m & ~seen),
                     "unseen_share": round(float((inner & ~seen).sum()) / max(int(inner.sum()), 1), 4),
                     "unseen_covered": round(float((inner & ~seen & m).sum()) / max(int((inner & ~seen).sum()), 1), 4)})
    return {k: round(float(np.mean([r[k] for r in rows if r[k] is not None] or [np.nan])), 3) for k in rows[0]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("sequences", nargs="+")
    ap.add_argument("--sources", type=int, default=6)
    ap.add_argument("--gaps", type=int, nargs="+", default=[-3, 3, 6])
    ap.add_argument("--out", default="results/real_error_budget.json")
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--variants", nargs="+", default=["kinect", "dav2"])
    a = ap.parse_args(argv)
    allrows = []
    for seq in a.sequences:
        clip = load_tum(seq, n=100, seconds=a.seconds)
        n = len(clip.frames)
        for i in np.linspace(3, n - 7, a.sources).round().astype(int):
            i = int(i)
            photo, cam, kin = clip.frames[i], clip.cams[i], clip.depths[i]
            held = [(clip.frames[i + g], clip.cams[i + g], clip.depths[i + g]) for g in a.gaps if 0 <= i + g < n]
            valid = np.isfinite(kin) & (kin > 0.2) & (kin < 6)
            true = GeometryResult(np.where(valid, kin, np.inf).astype(np.float32), valid, cam.K, None, True)
            row = {"seq": clip.name, "frame": i}
            geos = {"kinect": lambda: true, "dav2": lambda: predict(photo, cam, kin)}
            for v in a.variants:
                base, _, opt = v.partition(":")
                st = Settings(**({k: type(getattr(Settings(), k))(x) for k, x in (o.split("=") for o in opt.split(","))}
                                 if opt else {}))
                row[v] = score(lift(photo, geos[base](), st), cam, kin, held)
            print(json.dumps(row), flush=True)
            allrows.append(row)
    summ = {g: {k: round(float(np.mean([r[g][k] for r in allrows])), 3) for k in allrows[0][g]}
            for g in a.variants}
    print(json.dumps({"summary": summ}), flush=True)
    Path(a.out).write_text(json.dumps({"rows": allrows, "summary": summ}, indent=1))


if __name__ == "__main__":
    main()
