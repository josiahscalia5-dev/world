"""Panorama checks: wrap-around seam, unknown (black) area and pinching at the poles."""

from __future__ import annotations

import numpy as np


def panorama_findings(pano: np.ndarray, black_level: int = 0) -> dict:
    """pano: equirectangular (H,W,3) uint8. Returns {"seam", "unknown_share", "issues"}.

    seam: the mean colour step across the left/right wrap, divided by the typical step between neighbouring
    columns. About 1 means the wrap is invisible; above ~3 a vertical line shows where the panorama joins.
    """
    p = np.asarray(pano)
    if p.ndim != 3 or p.shape[2] < 3 or p.shape[1] < 8:
        raise ValueError("expected an (H, W, 3) panorama")
    x = p[..., :3].astype(np.float64)
    H, W = x.shape[:2]
    known = ~(p[..., :3] <= black_level).all(-1)
    lat = np.pi / 2 - (np.arange(H) + 0.5) / H * np.pi
    w = np.broadcast_to(np.cos(lat)[:, None], (H, W))
    unknown = round(float((w * ~known).sum() / w.sum()), 4)
    rows = known[:, 0] & known[:, -1] & (np.abs(lat) < np.radians(60))
    issues = []
    seam = None
    if rows.sum() >= 4:
        wrap = np.abs(x[rows, 0] - x[rows, -1]).mean()
        inner_ok = known[:, 1:] & known[:, :-1]
        inner = np.abs(np.diff(x, axis=1)).mean(-1)[rows[:, None] & inner_ok]
        typical = float(np.median(inner)) if inner.size else 0.0
        seam = round(float(wrap / max(typical, 1.0)), 2)
        if seam > 3:
            issues.append({"kind": "seam", "severity": "high" if seam > 6 else "medium",
                           "detail": f"visible join where the panorama wraps around ({seam:.1f}x the usual step)",
                           "fix": "regenerate the back view with outpainting across the wrap, or blend the seam"})
    if unknown > 0.02:
        issues.append({"kind": "unknown_area", "severity": "high" if unknown > 0.2 else "medium" if unknown > 0.05 else "low",
                       "detail": f"{unknown:.0%} of the sphere is empty (no splat or surface seen there)",
                       "fix": "add views toward the empty directions (expand / greedy view planning)"})
    for name, band in (("top", slice(0, max(1, H // 12))), ("bottom", slice(H - max(1, H // 12), H))):
        k = known[band]
        if k.any():
            spread = float(x[band][k].std(0).mean())
            if spread < 2.0 and k.mean() > 0.5:
                issues.append({"kind": "flat_pole", "severity": "low",
                               "detail": f"the {name} of the panorama is a single flat colour (likely stretched fill)",
                               "fix": "generate a view looking straight up/down"})
    return {"seam": seam, "unknown_share": unknown, "issues": issues}
