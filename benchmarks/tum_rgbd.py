"""Real-footage benchmark on the TUM RGB-D dataset. Written by Claude Duet.

TUM RGB-D (Sturm et al., IROS 2012, https://cvg.cit.tum.de/data/datasets/rgbd-dataset, CC BY 4.0) is real
hand-held Kinect video of offices and rooms. Every sequence has a motion-capture camera path (`groundtruth.txt`:
timestamp tx ty tz qx qy qz qw, camera-to-world of the optical centre) and a depth image per frame (16-bit PNG,
metres = value / 5000, 0 = no reading), registered to the colour camera. That gives real footage with true camera
path and true depth, which the synthetic suite cannot.

The colour video goes through `video_to_world` exactly like a user's upload: Orbis never sees the true depth or
path. Scoring reuses `benchmarks/video_metrics.py` (Sim(3) alignment, pose ATE, depth AbsRel / delta1, surface
F-score against the fused true depth). Kinect depth is itself noisy (about 1-2 % at 1-2 m, holes on dark, shiny
and far surfaces), so a few percent of AbsRel is the floor of what this benchmark can resolve.

    python -I benchmarks/tum_rgbd.py data/tum/rgbd_dataset_freiburg1_xyz --frames 24 --seconds 8 \\
        --out compare/tum_fr1_xyz.png

Writes a four-panel picture per row (real frame, initial reconstruction, improved reconstruction, remaining
depth error of the improved one, all from the same true camera, one that neither run used as input) and a JSON of
both runs' metrics. "Initial" is the
pipeline without video preparation (`prep=None`, the state before Duet's video work); "improved" is the current
default (`VideoPrep()`), unless --before / --after say otherwise.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orbis.camera import Camera  # noqa: E402

# Published colour-camera calibration (TUM "File Formats" page): fx fy cx cy k1 k2 p1 p2 k3.
# freiburg3 images are already undistorted. Depth is registered to the colour camera.
INTRINSICS = {
    "freiburg1": (517.3, 516.5, 318.6, 255.3, 0.2624, -0.9531, -0.0054, 0.0026, 1.1633),
    "freiburg2": (520.9, 521.0, 325.1, 249.7, 0.2312, -0.7849, -0.0033, -0.0001, 0.9172),
    "freiburg3": (535.4, 539.2, 320.1, 247.6, 0.0, 0.0, 0.0, 0.0, 0.0),
}
DEPTH_SCALE = 5000.0


@dataclass
class RealClip:
    name: str
    frames: list[np.ndarray]
    cams: list[Camera]
    depths: list[np.ndarray]  # metres, inf where the sensor gave nothing
    reference: list[np.ndarray]
    notes: dict = field(default_factory=dict)


def _read_list(path: Path) -> list[tuple[float, list[str]]]:
    rows = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        rows.append((float(parts[0]), parts[1:]))
    return rows


def _nearest(ts: np.ndarray, t: float) -> int:
    j = int(np.searchsorted(ts, t))
    cand = [k for k in (j - 1, j) if 0 <= k < len(ts)]
    return min(cand, key=lambda k: abs(ts[k] - t))


def _quat_to_R(qx, qy, qz, qw) -> np.ndarray:
    q = np.array([qw, qx, qy, qz], float)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _camera_model(seq: Path) -> tuple:
    for key, val in INTRINSICS.items():
        if key in seq.name:
            return val
    raise ValueError(f"cannot tell the TUM camera (freiburg1/2/3) from the folder name {seq.name!r}")


def load_tum(seq: str | Path, n: int = 24, seconds: float = 8.0, start: float = 0.0, width: int = 480,
             max_dt: float = 0.02) -> RealClip:
    """`n` frames evenly spaced over `seconds` of the sequence, starting `start` s in. Each colour frame is paired
    with the nearest depth image and true pose (within `max_dt` s; others are skipped), undistorted and resized to
    `width` (depth with nearest-neighbour so no false depths appear at edges)."""
    seq = Path(seq)
    rgb = _read_list(seq / "rgb.txt")
    dep = _read_list(seq / "depth.txt")
    gt = _read_list(seq / "groundtruth.txt")
    dts = np.array([t for t, _ in dep])
    gts = np.array([t for t, _ in gt])
    fx, fy, cx, cy, *dist = _camera_model(seq)
    K0 = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    t0 = rgb[0][0] + start
    want = np.linspace(t0, t0 + seconds, n)
    rts = np.array([t for t, _ in rgb])
    frames, cams, depths, used = [], [], [], []
    maps = None
    for t in want:
        i = _nearest(rts, t)
        tr = rts[i]
        j, k = _nearest(dts, tr), _nearest(gts, tr)
        if abs(dts[j] - tr) > max_dt or abs(gts[k] - tr) > max_dt or i in used:
            continue
        img = cv2.imread(str(seq / rgb[i][1][0]), cv2.IMREAD_COLOR)[..., ::-1]
        d = cv2.imread(str(seq / dep[j][1][0]), cv2.IMREAD_UNCHANGED).astype(np.float32) / DEPTH_SCALE
        h0, w0 = img.shape[:2]
        if maps is None:
            Knew = K0.copy()
            if any(dist):
                Knew, _ = cv2.getOptimalNewCameraMatrix(K0, np.array(dist), (w0, h0), 0)
            maps = (cv2.initUndistortRectifyMap(K0, np.array(dist), None, Knew, (w0, h0), cv2.CV_32FC1), Knew)
        (mx, my), Knew = maps
        img = cv2.remap(img, mx, my, cv2.INTER_LINEAR)
        d = cv2.remap(d, mx, my, cv2.INTER_NEAREST)
        s = width / w0
        h = int(round(h0 * s))
        img = cv2.resize(img, (width, h), interpolation=cv2.INTER_AREA)
        d = cv2.resize(d, (width, h), interpolation=cv2.INTER_NEAREST)
        K = Knew.copy()
        K[:2] *= s
        tx, ty, tz, qx, qy, qz, qw = map(float, gt[k][1][:7])
        c2w = np.eye(4)
        c2w[:3, :3] = _quat_to_R(qx, qy, qz, qw)
        c2w[:3, 3] = (tx, ty, tz)
        frames.append(np.ascontiguousarray(img))
        depths.append(np.where(d > 0, d, np.inf).astype(np.float64))
        cams.append(Camera(K, c2w, width, h))
        used.append(i)
    if len(frames) < 3:
        raise ValueError(f"only {len(frames)} frames of {seq.name} have depth and a true pose within {max_dt} s")
    path_len = float(sum(np.linalg.norm(a.center - b.center) for a, b in zip(cams, cams[1:])))
    return RealClip(seq.name, frames, cams, depths, frames,
                    {"source": "TUM RGB-D, CC BY 4.0", "start_s": start, "seconds": seconds,
                     "frames": len(frames), "camera_path_m": round(path_len, 3),
                     "valid_depth_share": round(float(np.mean([np.isfinite(d).mean() for d in depths])), 3)})


def _prep(spec: str):
    if spec in ("none", ""):
        return None
    from orbis.pipelines.video_prep import VideoPrep
    if spec == "default":
        return VideoPrep()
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


def _subclip(clip: RealClip, idx: list[int]) -> RealClip:
    return RealClip(clip.name, [clip.frames[i] for i in idx], [clip.cams[i] for i in idx],
                    [clip.depths[i] for i in idx], [clip.reference[i] for i in idx], dict(clip.notes))


def align_with_orientations(world, cams: list[Camera], ids: list[int]):
    """Sim(3) taking a world to ground truth, with the rotation fitted to the camera orientations (chordal mean of
    R_true R_est^T) and scale and shift then fitted to the centres. Centre-only alignment (Umeyama) leaves the
    rotation weakly fixed on short real camera paths, which tilts a rendered view by a few degrees; this one is
    used only for rendering from true cameras."""
    M = np.zeros((3, 3))
    for i in ids:
        M += cams[i].c2w[:3, :3] @ world.view(i).camera.c2w[:3, :3].T
    U, _, Vt = np.linalg.svd(M)
    R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    e = np.array([world.view(i).camera.center for i in ids])
    g = np.array([cams[i].center for i in ids])
    ec, gc = e - e.mean(0), g - g.mean(0)
    den = float((ec ** 2).sum())
    sc = float((gc * (ec @ R.T)).sum() / den) if den > 1e-12 else 1.0
    return sc, R, g.mean(0) - sc * R @ e.mean(0)


def _cam_in_world(cam: Camera, sim3) -> Camera:
    """The true camera expressed in a reconstructed world's own coordinates (inverse of the Sim(3) that takes the
    world to ground truth), so both worlds are rendered from exactly the same real viewpoint."""
    s, R, t = sim3
    c2w = np.eye(4)
    c2w[:3, :3] = R.T @ cam.c2w[:3, :3]
    c2w[:3, 3] = R.T @ (cam.center - t) / s
    return Camera(cam.K, c2w, cam.width, cam.height)


def _render_eval(world, sim3, cam: Camera, frame: np.ndarray, gt: np.ndarray):
    """Render from a true camera; returns rgb (uint8), depth error map (relative, nan = not comparable), PSNR."""
    from orbis.geometry.raster import render_gaussians
    rgb, depth, alpha = render_gaussians(world.gaussians, _cam_in_world(cam, sim3))
    rgb8 = (np.clip(np.asarray(rgb), 0, 1) * 255).astype(np.uint8)
    d = np.asarray(depth, np.float64) * sim3[0]
    m = np.isfinite(gt) & np.isfinite(d)
    e = np.full(gt.shape, np.nan)
    e[m] = np.abs(d[m] - gt[m]) / gt[m]
    mse = float(np.mean((rgb8.astype(np.float64) - frame.astype(np.float64)) ** 2))
    psnr = 10 * np.log10(255.0 ** 2 / max(mse, 1e-9))
    return rgb8, e, psnr, float(np.mean(alpha > 0.5))


def _err_tile(e: np.ndarray) -> np.ndarray:
    img = np.full(e.shape + (3,), 90, np.uint8)
    m = np.isfinite(e)
    g = (np.clip(np.where(m, e, 0) / 0.25, 0, 1) * 255).astype(np.uint8)
    if m.any():
        img[m] = cv2.applyColorMap(g[m].reshape(-1, 1), cv2.COLORMAP_INFERNO).reshape(-1, 3)[:, ::-1]
    return img


def run(clip: RealClip, before: str = "none", after: str = "default", rows: int = 2, out: str | None = None,
        candidates: int = 4, n_eval: int = 8, log=lambda *a: None) -> dict:
    """`clip` holds max_frames x `candidates` frames, as `load_frames` samples a video for keyframe selection. A
    run whose settings select keyframes gets all of them (and picks max_frames); a run without keyframe selection
    gets every `candidates`-th frame, exactly what it would read from the video file.

    Besides the per-view metrics, both worlds are rendered from `n_eval` true cameras that neither run used as an
    input frame ("novel views"), after each world's own Sim(3) alignment, and scored against the real frame
    (PSNR) and the Kinect depth (median relative error, share within 10 %)."""
    from benchmarks.run_video_suite import _models_and_settings
    from benchmarks.video_metrics import reconstruction_metrics
    from orbis.pipelines.video import video_to_world

    models, settings = _models_and_settings()
    max_frames = len(clip.frames) // candidates
    runs = []
    from dataclasses import replace
    base_settings = settings
    for spec in (before, after):
        spec_prep, _, spec_set = spec.partition("|")  # "default|video_depth_edges=drop": VideoPrep | Settings
        settings = replace(base_settings, **dict(kv.split("=") for kv in filter(None, spec_set.split(","))))
        prep = _prep(spec_prep)
        idx = list(range(len(clip.frames))) if prep is not None and prep.keyframes else \
            list(range(0, len(clip.frames), candidates))[:max_frames]
        sub = _subclip(clip, idx)
        t = time.time()
        try:
            w = video_to_world(f"tum:{clip.name}", models, settings, max_frames=max_frames,
                               frames=sub.frames, prep=prep, log=log)
        except Exception as e:  # a failed run is a result, not a crash of the benchmark
            runs.append({"settings": spec, "status": "failed", "error": str(e)[:300],
                         "seconds": round(time.time() - t, 1)})
            continue
        m = reconstruction_metrics(w, sub.cams, sub.depths)
        vp = w.meta.get("video_prep") or {}
        m.update(settings=spec, status="ok", seconds=round(time.time() - t, 1), tracking=w.meta.get("tracking"),
                 lens_check=vp.get("lens_check"), input_frames=len(idx))
        used = sorted(idx[v.id] for v in w.views)
        sim3 = align_with_orientations(w, sub.cams, [v.id for v in w.views])
        Ra = sim3[1]
        m["orientation_err_deg"] = round(float(np.median([np.degrees(np.arccos(np.clip(
            (np.trace(sub.cams[v.id].c2w[:3, :3].T @ Ra @ v.camera.c2w[:3, :3]) - 1) / 2, -1, 1))) for v in w.views])), 3)
        runs.append({**m, "_world": w, "_used": used, "_sim3": sim3})
    rep = {"clip": clip.name, "notes": clip.notes, "label": "real footage, true depth and camera path (TUM RGB-D)",
           "initial": {k: v for k, v in runs[0].items() if not k.startswith("_")},
           "improved": {k: v for k, v in runs[1].items() if not k.startswith("_")}}
    if all(r["status"] == "ok" for r in runs):
        used = set(runs[0]["_used"]) | set(runs[1]["_used"])
        span = (max(min(r["_used"]) for r in runs), min(max(r["_used"]) for r in runs))  # inside both worlds' span
        free = [i for i in range(span[0], span[1] + 1) if i not in used]
        evals = [free[int(round(k))] for k in np.linspace(0, len(free) - 1, min(n_eval, len(free)))] if free else []
        for key, r in (("initial", runs[0]), ("improved", runs[1])):
            res = [_render_eval(r["_world"], r["_sim3"], clip.cams[i], clip.frames[i], clip.depths[i]) for i in evals]
            errs = np.concatenate([x[1][np.isfinite(x[1])] for x in res]) if res else np.array([])
            rep[key]["novel_view"] = {
                "views": len(res),
                "psnr_db": round(float(np.mean([x[2] for x in res])), 2) if res else None,
                "depth_median_rel_err": round(float(np.median(errs)), 4) if errs.size else None,
                "depth_within_10pct": round(float(np.mean(errs < 0.10)), 4) if errs.size else None,
                "coverage": round(float(np.mean([x[3] for x in res])), 4) if res else None}
            r["_evals"] = dict(zip(evals, res))
        rep["eval_frames"] = evals
        if out and evals:
            pick = [evals[int(round(k))] for k in np.linspace(0, len(evals) - 1, min(rows, len(evals)))]
            picture_rows = []
            for i in pick:
                a, b = runs[0]["_evals"][i], runs[1]["_evals"][i]
                m0 = np.nanmedian(a[1]) if np.isfinite(a[1]).any() else float("nan")
                m1 = np.nanmedian(b[1]) if np.isfinite(b[1]).any() else float("nan")
                tiles = [_label(clip.frames[i], f"real frame {i} (not an input)"),
                         _label(a[0], f"initial ({a[2]:.1f} dB)"), _label(b[0], f"improved ({b[2]:.1f} dB)"),
                         _label(_err_tile(b[1]), f"remaining depth error {m1 * 100:.1f}% (was {m0 * 100:.1f}%)")]
                picture_rows.append(np.concatenate(tiles, 1))
            p = Path(out)
            p.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(p), np.concatenate(picture_rows, 0)[..., ::-1])
            rep["rows"] = [int(h) for h in pick]
            rep["picture"] = str(p)
            rep["picture_key"] = ("left to right: real frame (a camera position neither run used), initial "
                                  "reconstruction and improved reconstruction rendered from that true camera, and the "
                                  "improved world's depth error against the Kinect depth (black exact, yellow 25% or "
                                  "more off, grey no reading or nothing rendered); error values are per-picture medians")
    if out:
        Path(out).with_suffix(".json").write_text(json.dumps(rep, indent=1, default=str))
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sequence", help="an extracted TUM RGB-D sequence folder")
    ap.add_argument("--frames", type=int, default=24)
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--width", type=int, default=480)
    ap.add_argument("--before", default="none", help="'none' (no video prep), 'default', or VideoPrep flags a=1,b=0")
    ap.add_argument("--after", default="default")
    ap.add_argument("--rows", type=int, default=2)
    ap.add_argument("--candidates", type=int, default=4, help="frames sampled per output frame (VideoPrep default 4)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    clip = load_tum(a.sequence, a.frames * a.candidates, a.seconds, a.start, a.width)
    rep = run(clip, a.before, a.after, a.rows, a.out, a.candidates, log=print)
    print(json.dumps(rep, indent=1, default=str))


if __name__ == "__main__":
    main()
