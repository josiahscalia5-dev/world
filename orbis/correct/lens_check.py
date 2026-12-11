"""Automatic lens check for video reconstruction. Written by Claude Duet.

COLMAP estimates the focal length together with everything else, and on short clips with little vertical
coverage (letterbox bars, a HUD) it can be several percent off. That error is expensive: on the synthetic HUD
clip a focal 8.5 % short tripled the depth error of the world (AbsRel 0.04 -> 0.17), because the reconstruction
is stretched in depth against the camera path.

The check needs no ground truth. Depth maps from the depth model are each scaled to the SfM points of their own
frame, then warped into a frame a few steps later with the SfM poses. With the right lens they agree; with a wrong
lens the SfM structure is distorted and they disagree more (synthetic HUD clip: median disagreement 1.71 % at
the estimated focal, 1.52 % at the true one, 1.76 % at +9 %). So SfM is rerun with the focal fixed at a few
candidates around its own estimate, a parabola through the disagreement picks the best, and the new focal is
only accepted when it lowers the disagreement by a clear margin."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..camera import Camera
from ..geometry.align import fit_scale_shift
from ..geometry.backproject import depth_to_points


@dataclass
class LensCheck:
    steps: tuple[float, ...] = (0.9, 1.1)  # candidate focals, as factors of SfM's own estimate
    min_gain: float = 0.10  # accept a new focal only if it lowers the disagreement by at least this share (9-clip
    # suite: HUD 15-18 %, a wrong pick on the moving-object clip 6.5 %, clean 1-4 %)
    max_change: float = 0.15  # never move the focal further than this from SfM's estimate
    frames: int = 12  # frames scored (evenly spaced over the registered ones)
    gap: int = 2  # each scored frame is warped into the scored frame this many places later
    stride: int = 6  # pixel subsampling of the warped depth
    report: dict = field(default_factory=dict)


def disagreement(poses: dict, K: np.ndarray, sparse: dict, depths: dict, W: int, H: int,
                 gap: int = 2, stride: int = 6) -> float | None:
    """Median relative depth disagreement between frames `gap` apart, after each depth map is scaled to its own
    frame's SfM points. `depths`: {frame: (depth, valid)}. None when fewer than two frames can be compared."""
    scaled = {}
    for i, (d, v) in depths.items():
        if i not in poses or i not in sparse:
            continue
        uv, xyz, _ = sparse[i]
        if len(uv) < 10:
            continue
        cam = Camera(K, poses[i], W, H)
        _, z = cam.project(xyz)
        sp = np.full((H, W), np.nan)
        u = np.clip(uv[:, 0].astype(int), 0, W - 1)
        vv = np.clip(uv[:, 1].astype(int), 0, H - 1)
        sp[vv, u] = z
        fit = fit_scale_shift(d, sp, np.isfinite(sp) & v, mode="scale")
        if fit["ok"]:
            scaled[i] = (np.where(v, d * fit["scale"], np.inf), v)
    ids = sorted(scaled)
    errs = []
    for a, b in zip(ids, ids[gap:]):
        da, va = scaled[a]
        db, vb = scaled[b]
        ca, cb = Camera(K, poses[a], W, H), Camera(K, poses[b], W, H)
        P = depth_to_points(np.where(va, da, 1.0), ca)[va][::stride]
        uv, z = cb.project(P)
        u, v = np.floor(uv[:, 0]).astype(int), np.floor(uv[:, 1]).astype(int)
        ok = (u >= 0) & (v >= 0) & (u < W) & (v < H) & (z > 0)
        if ok.sum() < 50:
            continue
        ref = np.where(vb[v[ok], u[ok]], db[v[ok], u[ok]], np.nan)
        e = np.abs(z[ok] - ref) / ref
        if np.isfinite(e).sum() >= 50:
            errs.append(float(np.nanmedian(e)))
    return float(np.median(errs)) if errs else None


def _parabola_min(xs, ys) -> float | None:
    """x of the minimum of the parabola through three points, or None if it opens downwards."""
    a, b, _ = np.polyfit(np.asarray(xs, float), np.asarray(ys, float), 2)
    return None if a <= 0 else float(-b / (2 * a))


def check_lens(frames, sfm0: tuple, sfm_at, geo, res_level: int, cfg: LensCheck | None = None, log=print):
    """Pick the focal length that makes the depth maps agree best. `sfm0` = (poses, K, sparse, pts, cols) from
    SfM with a free focal; `sfm_at(f)` reruns SfM with the focal fixed at f (pixels) and returns the same tuple
    (or raises RuntimeError). Returns (sfm tuple to use, depth predictions made at its focal {frame: result},
    report)."""
    cfg = cfg or LensCheck()
    H, W = frames[0].shape[:2]
    f0 = float(sfm0[1][0, 0])
    ids_all = sorted(sfm0[0])
    pick = sorted({ids_all[int(round(k))] for k in np.linspace(0, len(ids_all) - 1, min(cfg.frames, len(ids_all)))})

    def predict(f):
        fov = float(np.degrees(2 * np.arctan(0.5 * W / f)))
        return {i: geo(frames[i], fov_x=fov, resolution_level=res_level) for i in pick}

    def score(sfm, preds):
        poses, K, sparse = sfm[0], sfm[1], sfm[2]
        return disagreement(poses, K, sparse, {i: (r.depth, r.valid) for i, r in preds.items() if i in poses},
                            W, H, cfg.gap, cfg.stride)

    tried = {f0: (sfm0, predict(f0))}
    scores = {f0: score(*tried[f0])}
    for k in cfg.steps:
        f = f0 * k
        try:
            s = sfm_at(f)
        except RuntimeError as e:
            log(f"[lens] SfM with focal {f:.1f} px failed: {e}")
            continue
        if len(s[0]) < 0.8 * len(ids_all):  # registered far fewer frames: not a fair comparison
            continue
        tried[f] = (s, predict(f))
        scores[f] = score(*tried[f])
    good = {f: v for f, v in scores.items() if v is not None}
    report = {"focal_sfm": round(f0, 2), "scores": {str(round(f, 1)): (None if v is None else round(v, 5))
                                                     for f, v in sorted(scores.items())}}
    if scores.get(f0) is None or len(good) < 2:
        report.update(focal=round(f0, 2), changed=False, reason="too few comparable runs")
        return sfm0, tried[f0][1], report
    best = min(good, key=good.get)
    if len(good) >= 3:
        fs = sorted(good, key=lambda f: abs(f - best))[:3]
        fp = _parabola_min(fs, [good[f] for f in fs])
        if fp is not None and abs(fp / f0 - 1) <= cfg.max_change and min(fs) <= fp <= max(fs) \
                and all(abs(fp - f) > 0.01 * f0 for f in good):
            try:
                s = sfm_at(fp)
                if len(s[0]) >= 0.8 * len(ids_all):
                    tried[fp] = (s, predict(fp))
                    good[fp] = scores[fp] = score(*tried[fp])
                    if good[fp] is None:
                        good.pop(fp)
                    report["scores"][str(round(fp, 1))] = None if scores[fp] is None else round(scores[fp], 5)
            except RuntimeError as e:
                log(f"[lens] SfM with focal {fp:.1f} px failed: {e}")
        best = min(good, key=good.get)
    gain = 1 - good[best] / good[f0]
    if best != f0 and gain >= cfg.min_gain and abs(best / f0 - 1) <= cfg.max_change:
        report.update(focal=round(best, 2), changed=True, gain=round(gain, 4))
        log(f"[lens] focal {f0:.1f} -> {best:.1f} px (cross-frame depth disagreement {good[f0]:.4f} -> {good[best]:.4f})")
        return tried[best][0], tried[best][1], report
    report.update(focal=round(f0, 2), changed=False, gain=round(gain, 4) if best != f0 else 0.0)
    log(f"[lens] focal {f0:.1f} px kept (best alternative lowers the disagreement by {gain * 100:.1f} %)")
    return sfm0, tried[f0][1], report
