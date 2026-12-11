"""Rotation-only camera tracking: the fallback when SfM cannot triangulate (the camera turned in place).

For a camera that only rotates, two frames are related by a homography H = K R K^-1, so each rotation and the
focal length can be recovered from feature matches alone. Written by Claude Duet for video V3 (AI_HANDOFF_BRIEF
§3.4, "rotation" clips make no world today). OpenCV only (SIFT, Apache-2.0 since 4.4).
"""

from __future__ import annotations

import cv2
import numpy as np


def _features(img: np.ndarray, mask: np.ndarray | None):
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img
    g = cv2.createCLAHE(2.0, (8, 8)).apply(g)  # lift faint texture (walls, sky, flat-shaded scenes)
    m = None if mask is None else np.where(mask, 0, 255).astype(np.uint8)
    # a low contrast threshold finds features on weak texture; RANSAC removes the extra bad matches
    return cv2.SIFT_create(nfeatures=4000, contrastThreshold=0.01).detectAndCompute(g, m)


def _match(f0, f1, ratio: float = 0.75):
    (k0, d0), (k1, d1) = f0, f1
    if d0 is None or d1 is None or len(k0) < 8 or len(k1) < 8:
        return np.zeros((0, 2)), np.zeros((0, 2))
    m = cv2.BFMatcher(cv2.NORM_L2).knnMatch(d0, d1, k=2)
    good = [a for a, *b in m if b and a.distance < ratio * b[0].distance]
    return (np.float64([k0[g.queryIdx].pt for g in good]).reshape(-1, 2),
            np.float64([k1[g.trainIdx].pt for g in good]).reshape(-1, 2))


def _nearest_rotation(M: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    return R


def _parallax(p0: np.ndarray, p1: np.ndarray, Hm: np.ndarray, width: int) -> float:
    """How far the homography misses the matches a moving camera explains (epipolar RANSAC inliers): median
    residual in thousandths of the image width. About 0.8 for a pure rotation (feature noise), 2.5 and more once
    the camera moves through a room."""
    Fm, inl = cv2.findFundamentalMat(p0, p1, cv2.FM_RANSAC, 1.0, 0.999)
    if Fm is None or inl is None or inl.sum() < 8:
        return 0.0
    m = inl.ravel() > 0
    q = cv2.perspectiveTransform(p0[m].reshape(-1, 1, 2), Hm).reshape(-1, 2)
    return float(np.median(np.linalg.norm(q - p1[m], axis=1)) / width * 1000)


def _K(f: float, W: int, H: int) -> np.ndarray:
    return np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])


def _rot_residual(Hs, f, W, H) -> float:
    """How far K^-1 H K is from a rotation (after normalising its scale), averaged over pairs."""
    K = _K(f, W, H)
    Ki = np.linalg.inv(K)
    r = []
    for Hm in Hs:
        M = Ki @ Hm @ K
        M = M / np.cbrt(np.linalg.det(M)) if np.linalg.det(M) > 0 else M
        s = np.linalg.svd(M, compute_uv=False)
        r.append(float(np.log(s[0] / s[2])))
    return float(np.mean(r)) if r else np.inf


def estimate_focal(Hs: list, W: int, H: int, fov_range=(30.0, 120.0)) -> tuple[float, float]:
    """Focal (px) that makes every pairwise homography closest to a pure rotation. Returns (focal, residual)."""
    lo, hi = [0.5 * W / np.tan(np.radians(a) / 2) for a in (fov_range[1], fov_range[0])]
    grid = np.geomspace(lo, hi, 60)
    res = [_rot_residual(Hs, f, W, H) for f in grid]
    k = int(np.argmin(res))
    a, b = grid[max(k - 1, 0)], grid[min(k + 1, len(grid) - 1)]
    fine = np.geomspace(a, b, 30)
    rf = [_rot_residual(Hs, f, W, H) for f in fine]
    j = int(np.argmin(rf))
    return float(fine[j]), float(rf[j])


def track_rotations(frames: list[np.ndarray], K: np.ndarray | None = None, mask: np.ndarray | None = None,
                    min_inliers: int = 20, max_skip: int = 3, min_inlier_ratio: float = 0.5,
                    max_focal_residual: float = 0.05, max_parallax: float = 1.5, log=print) -> dict:
    """Chains frame-to-frame rotations from homographies.

    Returns {"poses": {frame: 4x4 c2w, translation 0}, "K": 3x3, "registered": [...], "inlier_ratio": {...},
    "focal_residual": float | None, "median_inlier_ratio": float, "plausible": bool}. ``plausible`` is False when
    the homographies do not look like a camera turning in place (few RANSAC inliers, matches that fit a moving
    camera clearly better than a homography: median residual above ``max_parallax`` thousandths of the width, or
    no focal length makes them rotations); the caller should then not trust the poses. Frame 0 (or the first frame that links) is the identity. A frame that
    cannot be linked to the last placed frame within ``max_skip`` steps is left out. With K=None the focal length
    is estimated from the homographies.
    """
    n = len(frames)
    H_img, W_img = frames[0].shape[:2]
    feats = [_features(f, mask) for f in frames]
    pairs: dict[tuple[int, int], tuple[np.ndarray, float]] = {}
    parallax: dict[tuple[int, int], float] = {}

    def homography(i, j):
        if (i, j) not in pairs:
            p0, p1 = _match(feats[i], feats[j])
            if len(p0) < min_inliers:
                pairs[(i, j)] = (None, 0.0)
            else:
                Hm, inl = cv2.findHomography(p0, p1, cv2.RANSAC, 3.0)
                ok = Hm is not None and inl is not None and int(inl.sum()) >= min_inliers
                pairs[(i, j)] = (Hm if ok else None, float(inl.mean()) if inl is not None else 0.0)
                if ok:
                    parallax[(i, j)] = _parallax(p0, p1, Hm, W_img)
        return pairs[(i, j)]

    # link frames in order, skipping a few if a pair fails (blur, a flash)
    chain, last = [0], 0
    links: dict[int, tuple[int, np.ndarray]] = {}
    for j in range(1, n):
        for i in [c for c in chain[::-1] if j - c <= max_skip]:
            Hm, _ = homography(i, j)
            if Hm is not None:
                links[j] = (i, Hm)
                chain.append(j)
                break
    focal_res = None
    if K is None:
        Hs = [h for _, h in links.values()]
        if not Hs:
            raise RuntimeError("rotation tracking failed: no two frames could be matched")
        f, focal_res = estimate_focal(Hs, W_img, H_img)
        K = _K(f, W_img, H_img)
    K = np.asarray(K, np.float64)
    Ki = np.linalg.inv(K)
    # H maps frame i pixels to frame j pixels: x_j ~ K R_ji K^-1 x_i, with R_ji = R_j^T R_i for c2w rotations R
    Rw = {chain[0]: np.eye(3)}
    for j in chain[1:]:
        i, Hm = links[j]
        R_ji = _nearest_rotation(Ki @ Hm @ K / np.cbrt(max(np.linalg.det(Ki @ Hm @ K), 1e-12)))
        Rw[j] = Rw[i] @ R_ji.T
    poses = {}
    for j, R in Rw.items():
        M = np.eye(4)
        M[:3, :3] = R
        poses[j] = M
    ratios = {j: round(pairs[(links[j][0], j)][1], 3) for j in chain[1:]}
    med_ratio = float(np.median(list(ratios.values()))) if ratios else 0.0
    plx = [parallax[(links[j][0], j)] for j in chain[1:] if (links[j][0], j) in parallax]
    med_plx = float(np.median(plx)) if plx else np.inf
    # a homography only explains a scene when the camera did not move (or everything is far away): a moving
    # camera in a room leaves many matches off it, and K^-1 H K is then far from a rotation
    plausible = (len(poses) >= 2 and med_ratio >= min_inlier_ratio and med_plx <= max_parallax
                 and (focal_res is None or focal_res <= max_focal_residual))
    log(f"[rotation-track] placed {len(poses)}/{n} frames, focal {K[0, 0]:.1f}px"
        + (f" (estimated, residual {focal_res:.4f})" if focal_res is not None else ""))
    return {"poses": poses, "K": K, "registered": sorted(poses), "inlier_ratio": ratios, "focal_residual": focal_res,
            "median_inlier_ratio": round(med_ratio, 3), "parallax_per_mille": round(med_plx, 3) if plx else None,
            "plausible": bool(plausible)}
