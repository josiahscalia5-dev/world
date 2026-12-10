"""Video preparation before reconstruction (VIDEO_ROADMAP V2).

Real footage is not a clean frame sequence: hand-held video has motion blur and pauses, edited video has cuts,
gameplay has a HUD and letterbox bars, and auto-exposure changes brightness from frame to frame. Each function
here measures one of these on the frames themselves, so that reconstruction sees only sharp, distinct frames of
one place.

Keyframe selection (`select_keyframes`):
- blur: a frame whose sharpness (variance of the grey Laplacian) is below half the median of its +-5 neighbours;
- cut: between consecutive sharp frames, a hue/saturation histogram Bhattacharyya distance above 0.5, or fewer
  than 30 % of corner tracks surviving a forward-backward Lucas-Kanade check;
- duplicate: median track displacement below 0.5 px (a paused camera); pixels that never change over the whole
  video (a HUD, letterbox bars) are left out of the motion estimate, unless most of the frame is static;
- within each segment, keyframes are spread evenly over the accumulated camera motion (at least 1.5 % of the
  width apart), taking the sharpest frame within +-2 frames of each target; segments share the frame budget in
  proportion to their motion.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

ANALYSIS_SIDE = 320  # frames are analysed at most this large; motion is reported in full-resolution pixels
BLUR_RATIO, BLUR_NEIGHBOURS = 0.5, 5
CUT_HIST_DIST, CUT_TRACK_SURVIVAL = 0.5, 0.3
DUPLICATE_PX = 0.5
MIN_SPACING_FRAC = 0.015
PICK_WINDOW = 2
STATIC_STD = 3.0  # grey levels (0-255) over the whole video
_LK = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))


def sharpness(img: np.ndarray) -> float:
    """Variance of the grey Laplacian: low for blurred frames."""
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


@dataclass
class KeyframeSelection:
    indices: list[int]  # selected frames, in time order
    segments: list[list[int]]  # every frame index, split at cuts
    rejected: dict[str, list[int]] = field(default_factory=lambda: {"blur": [], "duplicate": []})


def _small(img: np.ndarray) -> tuple[np.ndarray, float]:
    s = min(1.0, ANALYSIS_SIDE / max(img.shape[:2]))
    if s < 1.0:
        img = cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
    return img, s


def _grey(img: np.ndarray) -> np.ndarray:
    """Grey image with its mean brightness normalized, so exposure changes do not break tracking."""
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    return np.clip(g * (128.0 / max(float(g.mean()), 1.0)), 0, 255).astype(np.uint8)


def _hs_hist(img: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    return cv2.calcHist([hsv], [0, 1], None, [30, 32], [0, 180, 0, 256])


def track_motion(g0: np.ndarray, g1: np.ndarray, ignore: np.ndarray | None = None) -> tuple[float, float] | None:
    """Forward-backward Lucas-Kanade between two grey images: (track survival, median displacement in px).

    None when the first image has too few corners to say anything (a textureless frame)."""
    corner_mask = None if ignore is None else (~ignore).astype(np.uint8) * 255
    p0 = cv2.goodFeaturesToTrack(g0, maxCorners=300, qualityLevel=0.01, minDistance=7, blockSize=7, mask=corner_mask)
    if p0 is None or len(p0) < 8:
        return None
    p1, st1, _ = cv2.calcOpticalFlowPyrLK(g0, g1, p0, None, **_LK)
    pb, st2, _ = cv2.calcOpticalFlowPyrLK(g1, g0, p1, None, **_LK)
    fb = np.linalg.norm((p0 - pb).reshape(-1, 2), axis=1)
    ok = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb < 1.0)
    if not ok.any():
        return 0.0, float("nan")
    disp = np.linalg.norm((p1 - p0).reshape(-1, 2)[ok], axis=1)
    return float(ok.mean()), float(np.median(disp))


def _budgets(motion: list[float], counts: list[int], total: int) -> list[int]:
    """Split `total` keyframes over segments in proportion to their motion, capped by their usable frames."""
    m = np.asarray(motion, float)
    w = m / m.sum() if m.sum() > 0 else np.asarray(counts, float) / max(sum(counts), 1)
    raw = w * total
    b = np.floor(raw).astype(int)
    for k in np.argsort(-(raw - b))[: total - int(b.sum())]:
        b[k] += 1
    b = np.minimum(np.maximum(b, np.asarray(counts) > 0), counts)  # every usable segment gets >= 1
    return b.tolist()


def select_keyframes(frames: list[np.ndarray], max_frames: int, min_frames: int = 3,
                     ignore: np.ndarray | None = None) -> KeyframeSelection:
    """Pick sharp, distinct keyframes spread over the camera motion; split the video at cuts.

    `ignore` (optional, frame-sized, True = never a scene pixel, e.g. a HUD mask) keeps static overlays out of
    the motion estimate."""
    n = len(frames)
    if n == 0:
        return KeyframeSelection([], [])
    small = [_small(f) for f in frames]
    scale = small[0][1]
    width = frames[0].shape[1]
    ign = None
    if ignore is not None:
        ign = cv2.resize(ignore.astype(np.uint8), small[0][0].shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0
    if n >= 3:  # pixels that never change (HUD, letterbox) cannot measure camera motion
        raw = np.stack([cv2.cvtColor(s, cv2.COLOR_RGB2GRAY) for s, _ in small]).astype(np.float32)
        static = raw.std(0) <= STATIC_STD
        if static.mean() < 0.5:  # most of the frame static: a tripod shot, keep everything
            ign = static if ign is None else (ign | static)
    greys = [_grey(s) for s, _ in small]
    sharp = np.array([sharpness(g) for g in greys])
    blur = []
    for i in range(n):
        nb = [sharp[j] for j in range(max(0, i - BLUR_NEIGHBOURS), min(n, i + BLUR_NEIGHBOURS + 1)) if j != i]
        if nb and sharp[i] < BLUR_RATIO * float(np.median(nb)):
            blur.append(i)
    chain = [i for i in range(n) if i not in set(blur)]  # sharp frames, in order

    # consecutive sharp frames: cut or not, and how far the camera moved (full-resolution px)
    starts, step, duplicate = [chain[0]], {chain[0]: 0.0}, []
    for a, b in zip(chain, chain[1:]):
        hist = cv2.compareHist(_hs_hist(small[a][0]), _hs_hist(small[b][0]), cv2.HISTCMP_BHATTACHARYYA)
        tr = track_motion(greys[a], greys[b], ign)
        if hist > CUT_HIST_DIST or (tr is not None and tr[0] < CUT_TRACK_SURVIVAL):
            starts.append(b)
            step[b] = 0.0
            continue
        d = float("nan") if tr is None else tr[1] / scale
        if np.isfinite(d) and d < DUPLICATE_PX:
            duplicate.append(b)
        step[b] = d
    bounds = starts[1:] + [n]
    segments = [list(range(s if k else 0, e)) for k, (s, e) in enumerate(zip(starts, bounds))]

    # accumulated motion along each segment's sharp frames (unknown steps count as the segment's median step)
    seg_chain, seg_cum = [], []
    for seg in segments:
        c = [i for i in seg if i in step]
        steps = np.array([step[i] for i in c], float)
        fill = np.nanmedian(steps[1:]) if np.isfinite(steps[1:]).any() else 1.0
        steps[0] = 0.0
        steps = np.where(np.isfinite(steps), steps, fill)
        seg_chain.append(c)
        seg_cum.append(np.cumsum(steps))
    dup = set(duplicate)
    usable = [[i for i in c if i not in dup] for c in seg_chain]
    budgets = _budgets([float(cum[-1]) for cum in seg_cum], [len(u) for u in usable], max_frames)

    indices = []
    for c, cum, use, k in zip(seg_chain, seg_cum, usable, budgets):
        if k <= 0 or not use:
            continue
        if k >= len(use):
            indices += use
            continue
        total = float(cum[-1])
        spacing = max(total / (k - 1), MIN_SPACING_FRAC * width) if k > 1 else np.inf
        targets = [total / 2] if k == 1 else [t * spacing for t in range(k) if t * spacing <= total + 1e-9]
        pos = {i: float(cum[j]) for j, i in enumerate(c)}
        half = spacing / 2  # a target's window must not reach its neighbours' targets
        chosen: list[int] = []
        for t in targets:
            p = c[int(np.argmin(np.abs(cum - t)))]
            window = [i for i in use if abs(i - p) <= PICK_WINDOW and abs(pos[i] - t) <= half and i not in chosen]
            if not window:
                rest = [i for i in use if i not in chosen]
                window = [min(rest, key=lambda i: abs(pos[i] - t))] if rest else []
            if window:
                chosen.append(max(window, key=lambda i: sharp[i]))
        indices += chosen
    indices = sorted(set(indices))
    if len(indices) < min_frames:  # the checks rejected too much: fall back to the sharpest frames
        indices = sorted(np.argsort(-sharp)[: min(n, max_frames)].tolist())
    return KeyframeSelection(indices, segments, {"blur": blur, "duplicate": duplicate})
