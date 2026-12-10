"""Mesh defect finder: floaters, depth-discontinuity streaks, holes, degenerate faces and tilt."""

from __future__ import annotations

import numpy as np

LABEL_SKY = 1


def mesh_components(faces: np.ndarray, n_verts: int) -> tuple[np.ndarray, np.ndarray]:
    """Connected components over shared vertices. Returns (face_comp (F,), comp_sizes in faces), largest first."""
    faces = np.asarray(faces, np.int64)
    if not len(faces):
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    lab = np.arange(n_verts, dtype=np.int64)
    a = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2]])
    b = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0]])
    while True:  # min-label propagation with pointer jumping
        m = np.minimum(lab[a], lab[b])
        new = lab.copy()
        np.minimum.at(new, a, m)
        np.minimum.at(new, b, m)
        new = new[new]
        while True:
            nxt = new[new]
            if np.array_equal(nxt, new):
                break
            new = nxt
        if np.array_equal(new, lab):
            break
        lab = new
    _, comp, sizes = np.unique(lab[faces[:, 0]], return_inverse=True, return_counts=True)
    order = np.argsort(-sizes, kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    return rank[comp.ravel()], sizes[order]


def _face_geom(v, f):
    p0, p1, p2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    cr = np.cross(p1 - p0, p2 - p0)
    area = 0.5 * np.linalg.norm(cr, axis=1)
    n = cr / np.maximum(2 * area, 1e-20)[:, None]
    emax = np.max(np.stack([np.linalg.norm(p1 - p0, axis=1), np.linalg.norm(p2 - p1, axis=1),
                            np.linalg.norm(p0 - p2, axis=1)], 1), 1)
    return (p0 + p1 + p2) / 3, n, area, emax


def streak_faces(verts, faces, eye=(0.0, 0.0, 0.0), min_angle: float = 0.08, max_cos: float = 0.17) -> np.ndarray:
    """Faces stretched along the view ray: the 'rubber sheet' a depth map leaves across an occluding edge.

    A face is a streak when its longest edge is longer than ``min_angle`` x its distance from ``eye`` and its
    normal is almost perpendicular to the ray (|cos| < max_cos). For a face a depth map makes, that edge runs
    along the ray, so the test means "a depth jump of more than 8% inside one pixel". A real floor seen at a
    grazing angle passes only within about 2 degrees of the horizon (256 px, 60 degree view); the default was
    raised from 0.02 after that check flagged 28% of an open floor.
    """
    v, f = np.asarray(verts, np.float64), np.asarray(faces, np.int64)
    if not len(f):
        return np.zeros(0, bool)
    c, n, area, emax = _face_geom(v, f)
    ray = c - np.asarray(eye, float)
    dist = np.linalg.norm(ray, axis=1)
    ray = ray / np.maximum(dist, 1e-12)[:, None]
    return (emax > min_angle * dist) & (np.abs((n * ray).sum(1)) < max_cos) & (area > 0)


def boundary_loops(faces: np.ndarray, max_len: int = 10_000) -> list[np.ndarray]:
    """Closed loops of boundary edges (edges used by one face), as vertex index arrays in walking order.

    Edges are taken in face winding, so a loop runs the way its faces do; vertices with several outgoing
    boundary edges (non-manifold) end the walk and their loop is skipped.
    """
    f = np.asarray(faces, np.int64)
    if not len(f):
        return []
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    key = np.sort(e, 1)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    be = e[cnt[inv.ravel()] == 1]
    if not len(be):
        return []
    starts, nout = np.unique(be[:, 0], return_counts=True)
    bad = set(starts[nout > 1].tolist())
    nxt = {int(a): int(b) for a, b in be if int(a) not in bad}
    loops, used = [], set()
    for s in list(nxt):
        if s in used:
            continue
        loop, cur = [s], nxt[s]
        used.add(s)
        while cur != s and cur in nxt and cur not in used and len(loop) <= max_len:
            used.add(cur)
            loop.append(cur)
            cur = nxt[cur]
        if cur == s and len(loop) >= 3:
            loops.append(np.asarray(loop, np.int64))
    return loops


def mesh_findings(verts, faces, face_label=None, eye=(0.0, 0.0, 0.0), floater_max_share: float = 0.002,
                  small_hole_max_edges: int = 24) -> dict:
    """Inspects a world mesh (world frame: OpenCV axes, first camera at ``eye``). Returns stats and issues.

    Sky faces (label 1) are left out: they are a backdrop, not geometry. Each issue has kind, severity,
    detail and the correction that addresses it (see ``orbis.correct``).
    """
    v = np.asarray(verts, np.float64)
    f = np.asarray(faces, np.int64)
    lab = np.full(len(f), -1) if face_label is None else np.asarray(face_label)
    keep = lab != LABEL_SKY
    f = f[keep]
    out: dict = {"faces": int(len(f)), "sky_faces": int((~keep).sum()), "issues": []}
    if not len(f):
        out["issues"].append({"kind": "empty", "severity": "high", "detail": "the mesh has no non-sky faces",
                              "fix": "rebuild the world"})
        return out
    bad_v = ~np.isfinite(v).all(1)
    c, n, area, emax = _face_geom(np.nan_to_num(v), f)
    degenerate = (area <= 1e-12) | bad_v[f].any(1)
    comp, sizes = mesh_components(f, len(v))
    main_faces = comp == 0
    lo, hi = c[main_faces].min(0), c[main_faces].max(0)
    diag = float(np.linalg.norm(hi - lo)) or 1.0
    small = sizes < max(20, floater_max_share * len(f))
    floater_comp = np.nonzero(small)[0]
    floater_faces = np.isin(comp, floater_comp)
    # a floater that hangs away from everything else is worse than a small chip on a wall
    far = 0
    if floater_faces.any():
        cc = np.zeros((len(sizes), 3))
        np.add.at(cc, comp, c)
        cc /= sizes[:, None]
        outside = ((cc[floater_comp] < lo - 0.02 * diag) | (cc[floater_comp] > hi + 0.02 * diag)).any(1)
        far = int(outside.sum())
    streak = streak_faces(v, f, eye)
    loops = boundary_loops(f)
    small_holes = [l for l in loops if len(l) <= small_hole_max_edges]
    from ..navigation.navgrid import estimate_up
    up = estimate_up(np.nan_to_num(v), f)
    tilt = float(np.degrees(np.arccos(np.clip(up @ np.array([0.0, -1.0, 0.0]), -1, 1))))
    tot_area = float(area.sum()) or 1.0
    out.update({
        "components": int(len(sizes)), "main_component_share": round(float(sizes[0]) / len(f), 4),
        "floater_components": int(len(floater_comp)), "floater_faces": int(floater_faces.sum()),
        "floaters_outside_main": far,
        "streak_faces": int(streak.sum()), "streak_area_share": round(float(area[streak].sum()) / tot_area, 4),
        "degenerate_faces": int(degenerate.sum()), "boundary_loops": len(loops), "small_holes": len(small_holes),
        "up_estimate": [round(float(x), 4) for x in up], "tilt_deg": round(tilt, 2),
        "extent_m": [round(float(x), 3) for x in hi - lo],
    })
    iss = out["issues"]
    if floater_faces.any():
        sev = "high" if far >= 5 or floater_faces.mean() > 0.02 else "medium" if far else "low"
        iss.append({"kind": "floaters", "severity": sev,
                    "detail": f"{len(floater_comp)} small loose pieces ({floater_faces.sum()} faces), {far} hanging outside the scene",
                    "fix": "remove_floaters"})
    if out["streak_area_share"] > 0.01:
        sev = "high" if out["streak_area_share"] > 0.08 else "medium" if out["streak_area_share"] > 0.03 else "low"
        iss.append({"kind": "streaks", "severity": sev,
                    "detail": f"{out['streak_area_share']:.1%} of the surface is stretched across depth edges",
                    "fix": "remove_streaks"})
    if small_holes:
        iss.append({"kind": "small_holes", "severity": "low" if len(small_holes) < 50 else "medium",
                    "detail": f"{len(small_holes)} small holes (up to {small_hole_max_edges} edges)",
                    "fix": "fill_small_holes"})
    if degenerate.any():
        iss.append({"kind": "degenerate", "severity": "low" if degenerate.mean() < 0.01 else "medium",
                    "detail": f"{int(degenerate.sum())} zero-area or invalid faces", "fix": "remove_degenerate"})
    if tilt > 3:
        iss.append({"kind": "tilt", "severity": "medium" if tilt > 8 else "low",
                    "detail": f"the floor is tilted {tilt:.1f} degrees from the world's up axis",
                    "fix": "level_floor"})
    return out
