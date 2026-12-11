"""Video preparation before reconstruction (VIDEO_ROADMAP V2).

Real footage is not a clean frame sequence: hand-held video has motion blur and pauses, edited video has cuts,
gameplay has a HUD and letterbox bars, and auto-exposure changes brightness from frame to frame. Each function
here measures one of these on the frames themselves, so that reconstruction sees only sharp, distinct frames of
one place.

Keyframe selection (`select_keyframes`):
- blur: a frame whose sharpness (variance of the grey Laplacian) is below half the median of its +-5 neighbours;
- cut: between consecutive sharp frames, a hue/saturation histogram Bhattacharyya distance above 0.5, or fewer
  than 30 % of corner tracks surviving a forward-backward Lucas-Kanade check, unless ORB matches between the two
  frames fit one epipolar geometry (`same_scene`: a fast camera move in one place, not a cut);
- duplicate: median track displacement below 0.5 px (a paused camera); pixels that never change over the whole
  video (a HUD, letterbox bars) are left out of the motion estimate, unless most of the frame is static;
- within each segment, keyframes are spread evenly over the accumulated camera motion (at least 1.5 % of the
  width apart), taking the sharpest frame within +-2 frames of each target; segments share the frame budget in
  proportion to their motion.

`prepare_frames` reconstructs one segment with the whole budget. When its sharp, distinct frames cannot fill the
budget (a short video or an exact frame list), its sharpest blurred frames fill the rest as geometry-only frames:
they add depth and parallax, but colour (splats, texture) and held-out evaluation use sharp frames only.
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
    sharpness: list[float] = field(default_factory=list)  # per input frame (variance of the grey Laplacian)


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


SAME_SCENE_MIN_INLIERS, SAME_SCENE_MIN_RATIO = 50, 0.5  # TUM fr1: same place 70-590 inliers (ratio >= 0.65),
# another office or the synthetic cut <= 31 (ratio <= 0.65 of a handful of matches)
_ORB = None


def same_scene(g0: np.ndarray, g1: np.ndarray, ignore: np.ndarray | None = None) -> tuple[bool, float]:
    """Do two grey frames show the same place, seen from cameras that moved too far for Lucas-Kanade? ORB matches
    (ratio test, mutual) are checked with a RANSAC fundamental matrix: a real camera move between views of one rigid
    scene leaves many matches consistent with one epipolar geometry, a cut to another place does not. Returns
    (same place, median displacement of the inliers in px). Written by Claude Duet after real TUM RGB-D footage
    (fast hand-held motion, 70-140 px between sampled frames) was split into false scenes by the LK check."""
    global _ORB
    if _ORB is None:
        _ORB = cv2.ORB_create(nfeatures=1500, fastThreshold=10)
    mask = None if ignore is None else (~ignore).astype(np.uint8) * 255
    k0, d0 = _ORB.detectAndCompute(g0, mask)
    k1, d1 = _ORB.detectAndCompute(g1, mask)
    if d0 is None or d1 is None or len(k0) < 20 or len(k1) < 20:
        return False, float("nan")
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    fwd = bf.knnMatch(d0, d1, k=2)
    back = {m.queryIdx: m.trainIdx for m in bf.match(d1, d0)}
    good = [p[0] for p in fwd if len(p) == 2 and p[0].distance < 0.8 * p[1].distance
            and back.get(p[0].trainIdx) == p[0].queryIdx]
    if len(good) < SAME_SCENE_MIN_INLIERS:
        return False, float("nan")
    a = np.float32([k0[m.queryIdx].pt for m in good])
    b = np.float32([k1[m.trainIdx].pt for m in good])
    F, inl = cv2.findFundamentalMat(a, b, cv2.FM_RANSAC, 1.5, 0.999)
    if F is None or inl is None:
        return False, float("nan")
    inl = inl.ravel().astype(bool)
    n_in = int(inl.sum())
    ok = n_in >= SAME_SCENE_MIN_INLIERS and n_in >= SAME_SCENE_MIN_RATIO * len(good)
    return ok, float(np.median(np.linalg.norm(b[inl] - a[inl], axis=1))) if n_in else float("nan")


def _motion_ignore(small: list[np.ndarray], ignore: np.ndarray | None = None) -> np.ndarray | None:
    """Pixels to keep out of motion estimates: the caller's mask plus pixels that never change over the video
    (HUD, letterbox), unless most of the frame is static (a tripod shot: then nothing is left out)."""
    ign = None
    if ignore is not None:
        ign = cv2.resize(ignore.astype(np.uint8), small[0].shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0
    if len(small) >= 3:
        raw = np.stack([cv2.cvtColor(s, cv2.COLOR_RGB2GRAY) for s in small]).astype(np.float32)
        static = raw.std(0) <= STATIC_STD
        if static.mean() < 0.5:
            ign = static if ign is None else (ign | static)
    return ign


def sequence_motion(frames: list[np.ndarray]) -> float:
    """Median camera motion between consecutive frames, in full-resolution pixels (0 when unmeasurable)."""
    if len(frames) < 2:
        return 0.0
    small = [_small(f) for f in frames]
    scale = small[0][1]
    ign = _motion_ignore([s for s, _ in small])
    greys = [_grey(s) for s, _ in small]
    d = [tr[1] / scale for a, b in zip(greys, greys[1:]) if (tr := track_motion(a, b, ign)) is not None]
    d = [x for x in d if np.isfinite(x)]
    return float(np.median(d)) if d else 0.0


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
    ign = _motion_ignore([s for s, _ in small], ignore)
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
        d = float("nan") if tr is None else tr[1] / scale
        if hist <= CUT_HIST_DIST and tr is not None and tr[0] < CUT_TRACK_SURVIVAL:
            # few tracks survive: a cut, or a fast camera move that LK cannot follow (real hand-held video)
            same, disp = same_scene(greys[a], greys[b], ign)
            if same:
                d = disp / scale
                tr = None  # judged by the geometric check, not by track survival
        if hist > CUT_HIST_DIST or (tr is not None and tr[0] < CUT_TRACK_SURVIVAL):
            starts.append(b)
            step[b] = 0.0
            continue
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
    return KeyframeSelection(indices, segments, {"blur": blur, "duplicate": duplicate}, sharp.tolist())


# ---- static overlays (HUD) and letterbox -----------------------------------------------------------------

OVERLAY_MIN_FRAMES, OVERLAY_MIN_MOTION_PX = 8, 2.0
LETTERBOX_LUMA, LETTERBOX_FRAC = 16, 0.98
OVERLAY_STD, OVERLAY_MIN_PX, OVERLAY_EDGE, OVERLAY_DILATE = 3.0, 25, 20.0, 2


@dataclass
class OverlayMask:
    mask: np.ndarray  # (H, W) bool, True = overlay pixel, never scene
    letterbox: tuple[int, int, int, int]  # black bars in px: top, bottom, left, right
    area_frac: float


def _border_run(flags: np.ndarray) -> int:
    k = 0
    while k < len(flags) and flags[k]:
        k += 1
    return k


def overlay_mask(frames: list[np.ndarray]) -> OverlayMask:
    """Pixels that belong to a static overlay (HUD, logo, cockpit, letterbox) rather than to the scene.

    A pixel is a candidate when its colour never changes (temporal std <= 3 of 255) although the camera moves
    (median motion >= 2 px over >= 8 frames; otherwise nothing can be told apart and the mask is empty). A
    candidate region is kept if it touches the letterbox or has crisp fixed edges: the mean Sobel magnitude of the
    temporal-median image on its inner boundary is >= 20. A uniform scene region (a wall) fails that test, because
    the pixels just outside it are covered by it most of the time as its edges move, so the median does not step
    there. Known limit: a uniform region whose outline does not move in the image (a horizon during a level pan)
    looks exactly like an overlay. Sky carries no geometry, so excluding it costs nothing."""
    H, W = frames[0].shape[:2]
    empty = OverlayMask(np.zeros((H, W), bool), (0, 0, 0, 0), 0.0)
    if len(frames) < OVERLAY_MIN_FRAMES or not sequence_motion(frames) >= OVERLAY_MIN_MOTION_PX:
        return empty
    greys = np.stack([cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames])
    dark = greys <= LETTERBOX_LUMA
    rows, cols = dark.mean(2).min(0) >= LETTERBOX_FRAC, dark.mean(1).min(0) >= LETTERBOX_FRAC
    top, bottom, left, right = _border_run(rows), _border_run(rows[::-1]), _border_run(cols), _border_run(cols[::-1])
    box = np.zeros((H, W), bool)
    box[:top], box[H - bottom:], box[:, :left], box[:, W - right:] = True, bottom > 0, True, right > 0

    s1, s2 = np.zeros((H, W, 3)), np.zeros((H, W, 3))
    for f in frames:
        x = f.astype(np.float64)
        s1 += x
        s2 += x * x
    n = len(frames)
    std = np.sqrt(np.maximum(s2 / n - (s1 / n) ** 2, 0.0)).max(2)
    med = np.median(greys, 0).astype(np.float32)
    edge = np.hypot(cv2.Sobel(med, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(med, cv2.CV_32F, 0, 1, ksize=3))
    near_box = cv2.dilate(box.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    count, lab, stats, _ = cv2.connectedComponentsWithStats((std <= OVERLAY_STD).astype(np.uint8), connectivity=8)
    keep = box.copy()
    for k in range(1, count):
        x, y, w, h, area = stats[k]
        if area < OVERLAY_MIN_PX:
            continue
        y0, y1, x0, x1 = max(y - 1, 0), min(y + h + 1, H), max(x - 1, 0), min(x + w + 1, W)
        comp = lab[y0:y1, x0:x1] == k
        if (comp & near_box[y0:y1, x0:x1]).any():
            keep[y0:y1, x0:x1] |= comp
            continue
        inner = comp & ~(cv2.erode(comp.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
        if inner.any() and float(edge[y0:y1, x0:x1][inner].mean()) >= OVERLAY_EDGE:
            keep[y0:y1, x0:x1] |= comp
    if keep.any():
        r = 2 * OVERLAY_DILATE + 1
        keep = cv2.dilate(keep.astype(np.uint8), np.ones((r, r), np.uint8)) > 0
    return OverlayMask(keep, (top, bottom, left, right), float(keep.mean()))


# ---- exposure normalization from SfM tracks --------------------------------------------------------------

EXPOSURE_RANGE = (8, 247)  # samples with any channel outside are clipped or noise: dropped
EXPOSURE_ITERS, EXPOSURE_MIN_SAMPLES = 8, 20


def _group_median(values: np.ndarray, groups: np.ndarray, n_groups: int) -> np.ndarray:
    order = np.argsort(groups, kind="stable")
    g, v = groups[order], values[order]
    cuts = np.flatnonzero(np.diff(g)) + 1
    out = np.zeros((n_groups, values.shape[1]))
    for ids, chunk in zip(np.split(g, cuts), np.split(v, cuts)):
        if len(ids):
            out[ids[0]] = np.median(chunk, axis=0)
    return out


def exposure_gains(frames: list[np.ndarray], sparse: dict) -> np.ndarray:
    """Per-frame colour gains (n_frames, 3) from SfM tracks, with median log gain 0 per channel.

    Every observation of a 3D point samples the 3x3 mean colour around its pixel. log colour = log albedo + log
    gain is solved by alternating medians over points and frames. Points seen in only one frame carry no
    information and are dropped; frames with fewer than 20 usable samples keep gain 1."""
    n = len(frames)
    fs, ps, cs = [], [], []
    for fi, obs in sparse.items():
        uv, _, pid = obs
        if len(uv) == 0:
            continue
        img = frames[fi].astype(np.float32)
        box = cv2.blur(img, (3, 3), borderType=cv2.BORDER_REFLECT)
        H, W = img.shape[:2]
        x = np.clip(np.floor(uv[:, 0]).astype(int), 0, W - 1)
        y = np.clip(np.floor(uv[:, 1]).astype(int), 0, H - 1)
        c = box[y, x]
        ok = np.all((c >= EXPOSURE_RANGE[0]) & (c <= EXPOSURE_RANGE[1]), axis=1)
        fs.append(np.full(int(ok.sum()), fi))
        ps.append(np.asarray(pid)[ok])
        cs.append(c[ok])
    gains = np.ones((n, 3))
    if not fs:
        return gains
    f, p, logc = np.concatenate(fs), np.concatenate(ps), np.log(np.concatenate(cs).astype(np.float64))
    for _ in range(2):  # dropping frames can leave points seen once, and the reverse
        multi = np.bincount(np.unique(np.stack([p, f], 1), axis=0)[:, 0])[p] >= 2 if len(p) else np.zeros(0, bool)
        f, p, logc = f[multi], p[multi], logc[multi]
        enough = np.bincount(f, minlength=n)[f] >= EXPOSURE_MIN_SAMPLES if len(f) else np.zeros(0, bool)
        f, p, logc = f[enough], p[enough], logc[enough]
    if len(f) == 0:
        return gains
    _, pi = np.unique(p, return_inverse=True)
    log_g = np.zeros((n, 3))
    for _ in range(EXPOSURE_ITERS):
        log_a = _group_median(logc - log_g[f], pi, int(pi.max()) + 1)
        log_g = _group_median(logc - log_a[pi], f, n)
    solved = np.unique(f)
    log_g[solved] -= np.median(log_g[solved], axis=0)
    gains[solved] = np.exp(log_g[solved])
    return gains


def apply_gains(frames: list[np.ndarray], gains: np.ndarray) -> list[np.ndarray]:
    """Divide each frame by its gain: every frame then has the median exposure."""
    out = []
    for img, g in zip(frames, gains):
        if np.allclose(g, 1.0):
            out.append(img)
            continue
        out.append(np.clip(np.round(img.astype(np.float32) / np.asarray(g, np.float32)), 0, 255).astype(np.uint8))
    return out


# ---- the preparation step of video_to_world ---------------------------------------------------------------


@dataclass
class VideoPrep:
    keyframes: bool = True  # keyframe selection: blur, pauses, cuts, even spacing over the camera motion
    overlay: bool = True  # static overlays (HUD, letterbox) never become scene
    overlay_depth: bool = True  # ...and the depth model never sees them: bars cropped, the rest inpainted (Duet)
    lens_check: bool | None = None  # rerun SfM at a few fixed focals, keep the one whose depth maps agree best
    # (Duet). None = automatic: on when a static overlay or letterbox covers over 5 % of the frame, where COLMAP's
    # focal was measured to go wrong; True/False forces it
    exposure: bool = True  # per-frame gains from SfM tracks, divided out before depth and fusion
    candidates_per_frame: int = 4  # a video is sampled at max_frames x this, then keyframes are selected
    segment: int | None = None  # after cuts: which segment to reconstruct (0-based); None = the one with most keyframes


def prepare_frames(frames: list[np.ndarray], prep: VideoPrep, max_frames: int,
                   log=print) -> tuple[list[np.ndarray], list[int], np.ndarray | None, dict]:
    """Frames to reconstruct, their numbers in the input, the overlay mask (or None) and a report.

    An edited video can show several places; SfM cannot join them, so only the segment with the most keyframes
    is reconstructed, with keyframes re-selected inside it from the whole frame budget, and the log says so.
    Blurred frames that fill a budget the sharp frames cannot are listed in report["geometry_only"]."""
    n = len(frames)
    info: dict = {"input_frames": n, "overlay_area": 0.0, "letterbox": [0, 0, 0, 0]}
    mask = None
    if prep.overlay:
        ov = overlay_mask(frames)
        info.update(overlay_area=round(ov.area_frac, 4), letterbox=[int(v) for v in ov.letterbox])
        mask = ov.mask if ov.mask.any() else None
    if prep.keyframes:
        sel = select_keyframes(frames, max_frames, ignore=mask)
        seg, sub = list(range(n)), sel
        if len(sel.segments) > 1:
            per_seg = [[i for i in sel.indices if s[0] <= i <= s[-1]] for s in sel.segments]
            best = max(range(len(per_seg)), key=lambda k: len(per_seg[k]))
            if prep.segment is not None:
                if not 0 <= prep.segment < len(sel.segments):
                    raise ValueError(f"segment {prep.segment} requested, but the video has {len(sel.segments)} segments")
                best = prep.segment
            seg = sel.segments[best]  # the only place reconstructed: it gets the whole frame budget
            sub = select_keyframes([frames[i] for i in seg], max_frames, ignore=mask)
            log(f"[prep] {len(sel.segments)} segments (cuts before frames {[s[0] for s in sel.segments[1:]]}); "
                f"reconstructing segment {best + 1}, frames {seg[0]}-{seg[-1]} "
                f"({len(sub.indices)} keyframes): SfM cannot join different places")
        keep = [seg[i] for i in sub.indices]
        # blurred frames fill a budget the sharp frames cannot: they add depth, never colour (video_to_world)
        spare = max(max_frames - len(keep), 0)
        blur = sorted((i for i in sub.rejected["blur"] if seg[i] not in keep), key=lambda i: -sub.sharpness[i])
        fill = sorted(seg[i] for i in blur[:spare])
        keep = sorted(keep + fill)
        info.update(keyframes=keep, geometry_only=fill, segments=[[s[0], s[-1]] for s in sel.segments],
                    segment=sel.segments.index(seg) if len(sel.segments) > 1 else 0, rejected=sel.rejected)
    else:
        keep = sorted(set(np.linspace(0, n - 1, min(n, max_frames)).round().astype(int).tolist()))
    log(f"[prep] {len(keep)}/{n} frames kept; overlay {info['overlay_area'] * 100:.1f} % of the frame")
    return [frames[i] for i in keep], keep, mask, info
