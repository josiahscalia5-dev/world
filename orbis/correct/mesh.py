"""Mesh corrections on dicts of arrays: verts, faces, colors, face_view, face_label (the mesh.npz keys)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..inspect.mesh import LABEL_SKY, boundary_loops, mesh_components, mesh_findings, streak_faces

KEYS = ("verts", "faces", "colors", "face_view", "face_label")


def _keep_faces(m: dict, keep: np.ndarray) -> dict:
    f = np.asarray(m["faces"])[keep]
    used = np.unique(f)
    remap = np.full(len(m["verts"]), -1, np.int64)
    remap[used] = np.arange(len(used))
    out = dict(m)
    out["verts"] = np.asarray(m["verts"])[used]
    out["faces"] = remap[f].astype(np.asarray(m["faces"]).dtype)
    if "colors" in m and len(m["colors"]) == len(m["verts"]):
        out["colors"] = np.asarray(m["colors"])[used]
    for k in ("face_view", "face_label"):
        if k in m and len(m[k]) == len(m["faces"]):
            out[k] = np.asarray(m[k])[keep]
    return out


def _labels(m):
    lab = m.get("face_label")
    return np.full(len(m["faces"]), -1) if lab is None or len(lab) != len(m["faces"]) else np.asarray(lab)


def remove_degenerate(m: dict) -> tuple[dict, dict]:
    v, f = np.asarray(m["verts"], np.float64), np.asarray(m["faces"], np.int64)
    if not len(f):
        return m, {"removed_faces": 0}
    finite = np.isfinite(v).all(1)
    vv = np.nan_to_num(v)
    area = 0.5 * np.linalg.norm(np.cross(vv[f[:, 1]] - vv[f[:, 0]], vv[f[:, 2]] - vv[f[:, 0]]), axis=1)
    bad = (area <= 1e-12) | ~finite[f].all(1) | (f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2]) | (f[:, 0] == f[:, 2])
    return _keep_faces(m, ~bad), {"removed_faces": int(bad.sum())}


def remove_floaters(m: dict, max_share: float = 0.002, min_faces: int = 20) -> tuple[dict, dict]:
    """Drops small loose pieces of the non-sky surface. Sky faces are kept as they are."""
    f = np.asarray(m["faces"], np.int64)
    sky = _labels(m) == LABEL_SKY
    idx = np.nonzero(~sky)[0]
    if not len(idx):
        return m, {"removed_faces": 0, "removed_pieces": 0}
    comp, sizes = mesh_components(f[idx], len(m["verts"]))
    small = sizes < max(min_faces, max_share * len(idx))
    small[0] = False                           # never the main body
    drop = np.zeros(len(f), bool)
    drop[idx] = small[comp]
    return _keep_faces(m, ~drop), {"removed_faces": int(drop.sum()), "removed_pieces": int(small.sum())}


def remove_streaks(m: dict, eye=(0.0, 0.0, 0.0), min_angle: float = 0.08, max_cos: float = 0.17) -> tuple[dict, dict]:
    """Cuts faces stretched across occluding edges (seen from ``eye``), leaving a clean gap the next view or
    the hidden background layer can fill, instead of a smeared wall."""
    sky = _labels(m) == LABEL_SKY
    s = streak_faces(m["verts"], m["faces"], eye, min_angle, max_cos) & ~sky
    return _keep_faces(m, ~s), {"removed_faces": int(s.sum())}


def fill_small_holes(m: dict, max_edges: int = 24, max_span_factor: float = 6.0) -> tuple[dict, dict]:
    """Closes small boundary loops with a fan around a new centre vertex (colour = loop mean).

    A loop is filled only when it has at most ``max_edges`` edges and is no wider than ``max_span_factor`` x the
    median mesh edge, so the open outer border of a depth mesh and real openings (doors, windows) stay open.
    """
    v = np.asarray(m["verts"], np.float64)
    f = np.asarray(m["faces"], np.int64)
    if not len(f):
        return m, {"filled_holes": 0, "added_faces": 0}
    e = np.linalg.norm(v[f[:, 1]] - v[f[:, 0]], axis=1)
    med = float(np.median(e)) or 1.0
    new_v, new_c, new_f, new_l, new_view = [], [], [], [], []
    cols = m.get("colors")
    has_c = cols is not None and len(cols) == len(v)
    fv = m.get("face_view")
    has_fv = fv is not None and len(fv) == len(f)
    vert_view = None
    if has_fv:
        vert_view = np.full(len(v), -1, np.int64)
        vert_view[f.ravel()] = np.repeat(np.asarray(fv), 3)
    nv = len(v)
    filled = 0
    for loop in boundary_loops(f, max_len=max_edges + 1):
        if len(loop) > max_edges:
            continue
        p = v[loop]
        cen = p.mean(0)
        if np.linalg.norm(p - cen, axis=1).max() * 2 > max_span_factor * med:
            continue
        ci = nv + len(new_v)
        new_v.append(cen)
        if has_c:
            new_c.append(np.asarray(cols)[loop].mean(0))
        for a, b in zip(loop, np.roll(loop, -1)):
            new_f.append((b, a, ci))           # boundary runs with its faces; the patch runs the other way
            new_l.append(-1)
            if has_fv:
                new_view.append(vert_view[a])
        filled += 1
    if not filled:
        return m, {"filled_holes": 0, "added_faces": 0}
    out = dict(m)
    out["verts"] = np.concatenate([np.asarray(m["verts"]), np.asarray(new_v, np.asarray(m["verts"]).dtype)])
    out["faces"] = np.concatenate([f, np.asarray(new_f, np.int64)]).astype(np.asarray(m["faces"]).dtype)
    if has_c:
        out["colors"] = np.concatenate([np.asarray(cols), np.asarray(new_c, np.asarray(cols).dtype)])
    if "face_label" in m and len(m["face_label"]) == len(f):
        out["face_label"] = np.concatenate([np.asarray(m["face_label"]), np.asarray(new_l, np.asarray(m["face_label"]).dtype)])
    if has_fv:
        out["face_view"] = np.concatenate([np.asarray(fv), np.asarray(new_view, np.asarray(fv).dtype)])
    return out, {"filled_holes": filled, "added_faces": len(new_f)}


def level_rotation(up_estimate, target=(0.0, -1.0, 0.0)) -> np.ndarray:
    """3x3 rotation that turns the measured up direction onto the world's up axis (-Y in OpenCV axes)."""
    a = np.asarray(up_estimate, float)
    a /= np.linalg.norm(a)
    b = np.asarray(target, float)
    b /= np.linalg.norm(b)
    v, c = np.cross(a, b), float(a @ b)
    if c < -0.999999:
        return np.diag([1.0, -1.0, -1.0])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1 + c)


def apply_rotation(m: dict, R: np.ndarray, pivot=(0.0, 0.0, 0.0)) -> dict:
    out = dict(m)
    p = np.asarray(pivot, float)
    out["verts"] = ((np.asarray(m["verts"], np.float64) - p) @ np.asarray(R).T + p).astype(np.asarray(m["verts"]).dtype)
    return out


def correct_mesh(m: dict, fixes=("remove_degenerate", "remove_streaks", "remove_floaters", "fill_small_holes"),
                 eye=(0.0, 0.0, 0.0), level: bool = False) -> tuple[dict, list[dict]]:
    """Applies corrections in a safe order. Levelling (a rotation of the whole world) runs only with
    ``level=True``, because cameras and splats must turn with the mesh; its matrix is returned in the log."""
    log = []
    steps = {"remove_degenerate": lambda x: remove_degenerate(x),
             "remove_streaks": lambda x: remove_streaks(x, eye),
             "remove_floaters": lambda x: remove_floaters(x),
             "fill_small_holes": lambda x: fill_small_holes(x)}
    for name in ("remove_degenerate", "remove_streaks", "remove_floaters", "fill_small_holes"):
        if name in fixes:
            m, info = steps[name](m)
            log.append({"step": name, **info})
    if level or "level_floor" in fixes:
        from ..navigation.navgrid import estimate_up
        up = estimate_up(m["verts"], np.asarray(m["faces"])[_labels(m) != LABEL_SKY])
        R = level_rotation(up)
        entry = {"step": "level_floor", "rotation": np.round(R, 6).tolist(), "applied": bool(level)}
        if level:
            m = apply_rotation(m, R, eye)
        log.append(entry)
    return m, log


def correct_world(world_dir, fixes=None, out_name: str = "mesh_corrected.npz") -> dict:
    """Inspects ``<world_dir>/mesh.npz``, applies the corrections it asks for and writes ``out_name`` beside
    it with a before/after summary in ``corrections.json``. Levelling is reported, not applied."""
    world_dir = Path(world_dir)
    z = np.load(world_dir / "mesh.npz")
    m = {k: z[k] for k in KEYS if k in z.files}
    before = mesh_findings(m["verts"], m["faces"], m.get("face_label"))
    if fixes is None:
        fixes = [i["fix"] for i in before["issues"]]
    m2, log = correct_mesh(m, fixes)
    after = mesh_findings(m2["verts"], m2["faces"], m2.get("face_label"))
    np.savez_compressed(world_dir / out_name, **m2)
    summary = {"input": "mesh.npz", "output": out_name, "steps": log,
               "before": {k: before.get(k) for k in ("faces", "floater_faces", "streak_area_share", "small_holes", "tilt_deg")},
               "after": {k: after.get(k) for k in ("faces", "floater_faces", "streak_area_share", "small_holes", "tilt_deg")}}
    (world_dir / "corrections.json").write_text(json.dumps(summary, indent=1))
    return summary
