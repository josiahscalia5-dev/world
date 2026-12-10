"""World editing: select by text (CLIPSeg) or 3D box, then remove / move / recolor /
regenerate. Selections are lifted from pixels to 3D through each Gaussian's and face's
source view, and stored as labelled anchors in spatial memory."""

from __future__ import annotations

import numpy as np

from ..camera import Camera
from ..geometry.gaussians import GaussianCloud
from ..world import LABEL_LAYER, LABEL_SKY, World


def select(world: World, models=None, query: str | None = None, box=None, thresh: float = 0.45) -> dict:
    g, m = world.gaussians, world.mesh
    gsel = np.zeros(len(g), bool)
    fsel = np.zeros(m.n_faces, bool)
    info = {"query": query, "box": box, "per_view": []}
    if box is not None:
        lo, hi = np.asarray(box[:3]), np.asarray(box[3:])
        gsel |= np.all((g.means >= lo) & (g.means <= hi), 1)
        cen = m.verts[m.faces].mean(1)
        fsel |= np.all((cen >= lo) & (cen <= hi), 1)
    if query:
        seg = models.get("segment")
        cen = m.verts[m.faces].mean(1) if m.n_faces else np.zeros((0, 3))
        for v in world.views:
            if v.kind == "holdout":
                continue
            p = seg(v.image, [query])[0]
            t = max(thresh, 0.5 * float(p.max()))
            mask = p >= t
            if not mask.any():
                continue
            H, W = mask.shape
            mv = (g.view_id == v.id) & (g.label != LABEL_SKY) & (g.label != LABEL_LAYER)
            hit = np.zeros(len(g), bool)
            hit[mv] = mask.reshape(-1)[g.pix[mv]]
            gsel |= hit
            fv = (m.face_view == v.id) & (m.face_label != LABEL_SKY) & (m.face_label != LABEL_LAYER)
            uv, z = v.camera.project(cen[fv])
            u = np.clip(uv[:, 0].astype(int), 0, W - 1)
            vv = np.clip(uv[:, 1].astype(int), 0, H - 1)
            fh = np.zeros(m.n_faces, bool)
            fh[fv] = mask[vv, u] & (z > 0)
            fsel |= fh
            info["per_view"].append({"view": v.id, "mask_frac": round(float(mask.mean()), 4), "score_max": round(float(p.max()), 3),
                                     "gaussians": int(hit.sum())})
        if gsel.any() and world.memory is not None:
            info["anchor"] = world.memory.add_anchor(query, g.means[gsel], float(max([r["score_max"] for r in info["per_view"]] or [0])), -1)
    # reject statistical outliers of the selection (mask bleeding onto the far background)
    if gsel.sum() > 50:
        pts = g.means[gsel]
        med = np.median(pts, 0)
        d = np.linalg.norm(pts - med, axis=1)
        cut = np.median(d) + 3 * 1.4826 * np.median(np.abs(d - np.median(d)))
        idx = np.nonzero(gsel)[0]
        gsel[idx[d > cut]] = False
    info["gaussians"] = int(gsel.sum())
    info["faces"] = int(fsel.sum())
    return {"g": gsel, "f": fsel, "info": info}


def _best_view(world: World, gsel: np.ndarray) -> int:
    vids, cnt = np.unique(world.gaussians.view_id[gsel], return_counts=True)
    return int(vids[np.argmax(cnt)]) if len(vids) else world.views[0].id


def apply_edit(world: World, models, s, query=None, box=None, op="remove", translate=(0, 0, 0), rgb=None,
               prompt: str = "", seed: int = 0) -> dict:
    sel = select(world, models, query, box)
    gsel, fsel = sel["g"], sel["f"]
    rep = {"op": op, "selection": sel["info"]}
    if not gsel.any() and not fsel.any():
        rep["status"] = "empty selection - nothing changed"
        return rep
    if op == "remove" or op == "regenerate":
        vid = _best_view(world, gsel)
        world.gaussians = world.gaussians.subset(~gsel)
        world.mesh = world.mesh.keep_faces(~fsel)
        rep["removed_gaussians"] = int(gsel.sum())
        rep["removed_faces"] = int(fsel.sum())
        if op == "regenerate":
            # re-render from the view that showed the object best: the removed region is now
            # a hole, which the expansion machinery inpaints and fuses consistently
            # expand_view fuses only a gated result, so use the world-building retry policy: new
            # seeds, and a soft accept (seam <= seam_soft_max, flagged) only on the last attempt
            from .generate import _attempt
            v = world.view(vid)
            p = prompt or world.meta.get("plan", {}).get("keyframe_prompt") or world.meta.get("prompt", "")
            records: list = []
            ok = _attempt(world, f"edit:regenerate:view{vid}", Camera(v.camera.K, v.camera.c2w, v.camera.width,
                                                                       v.camera.height),
                          p, "", models, s, seed, 2, records, lambda *_: None, None, phase="edit",
                          min_hole_frac=0.0005)
            last = records[-1]
            rep["regenerate"] = {"from_view": vid, "attempts": len(records), "resolved": ok,
                                 **{k: last.get(k) for k in ("hole_frac", "seam_rel_err", "accepted", "soft_accept",
                                                             "skipped", "note")}}
    elif op == "move":
        T = np.asarray(translate, np.float32)
        g = world.gaussians
        g.means[gsel] += T
        used = np.unique(world.mesh.faces[fsel])
        world.mesh.verts[used] += T
        rep["moved_by"] = T.tolist()
    elif op == "recolor":
        tint = np.asarray(rgb if rgb is not None else (1.0, 0.3, 0.3), np.float32)
        g = world.gaussians
        lum = g.colors[gsel].mean(1, keepdims=True)
        g.colors[gsel] = np.clip(lum * tint * 1.6, 0, 1)
        used = np.unique(world.mesh.faces[fsel])
        l2 = world.mesh.colors[used].mean(1, keepdims=True)
        world.mesh.colors[used] = np.clip(l2 * tint * 1.6, 0, 1)
        rep["tint"] = tint.tolist()
    world.log("edit", **{k: v for k, v in rep.items() if k != "selection"}, query=query)
    rep["status"] = "ok"
    return rep


def insert_mesh(world: World, verts: np.ndarray, faces: np.ndarray, colors: np.ndarray, T: np.ndarray, n_samples: int = 50_000):
    """Insert an external asset (e.g. from an object generator) as mesh + surface Gaussians."""
    from ..world import MeshData
    V = verts @ T[:3, :3].T + T[:3, 3]
    m = MeshData(V.astype(np.float32), faces.astype(np.int64), colors.astype(np.float32),
                 np.full(len(faces), -1, np.int32), np.full(len(faces), -1, np.int16))
    world.mesh = MeshData.concat([world.mesh, m])
    a, b, c = V[faces[:, 0]], V[faces[:, 1]], V[faces[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    rng = np.random.default_rng(0)
    fi = rng.choice(len(faces), n_samples, p=area / area.sum())
    r1, r2 = rng.random(n_samples), rng.random(n_samples)
    s1 = np.sqrt(r1)
    P = (1 - s1)[:, None] * a[fi] + (s1 * (1 - r2))[:, None] * b[fi] + (s1 * r2)[:, None] * c[fi]
    C = colors[faces[fi, 0]]
    sc = np.sqrt(area.sum() / n_samples) * 0.7
    g = GaussianCloud(P.astype(np.float32), np.full((n_samples, 3), sc, np.float32),
                      np.tile(np.array([1, 0, 0, 0], np.float32), (n_samples, 1)), np.full(n_samples, 0.95, np.float32),
                      C.astype(np.float32), np.full(n_samples, -1, np.int32), np.full(n_samples, -1, np.int64),
                      np.full(n_samples, -1, np.int16))
    world.gaussians = GaussianCloud.concat([world.gaussians, g])
    world.log("insert_mesh", faces=int(len(faces)))
