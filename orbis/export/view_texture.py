"""Photo-textured parts of an exported mesh (Duet, second account).

A face that the photo (or video frame) saw is textured with that photo itself: its UVs are where its corners project
into the view, and the material's texture is the view's image at full resolution. This is lossless and needs no UV
atlas. Before, every face went through one 2048x2048 xatlas atlas that shares texture space by 3D surface area, so
in an outdoor scene far surfaces (sky band, distant backdrop, estimated surroundings) took almost all of it and the
scene itself got under one texel per triangle (blocky, smeared .glb). Only the remaining faces (hidden background,
estimated surroundings, faces outside their view) still go through the atlas.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from ..world import LABEL_LAYER, LABEL_NONE, MeshData, World


def view_textured_parts(mesh: MeshData, world: World, max_side: int = 4096):
    """Returns ([(view_id, MeshData, uv (N,2) float32, PIL image)], rest MeshData)."""
    parts = []
    taken = np.zeros(mesh.n_faces, bool)
    for v in world.views:
        sel = (mesh.face_view == v.id) & (mesh.face_label == LABEL_NONE) & ~taken
        if not sel.any():
            continue
        F = mesh.faces[sel]
        used = np.unique(F)
        uvp, z = v.camera.project(mesh.verts[used].astype(np.float64))
        W, H = v.camera.width, v.camera.height
        okv = np.zeros(len(mesh.verts), bool)
        okv[used] = (z > 0) & (uvp[:, 0] >= 0) & (uvp[:, 1] >= 0) & (uvp[:, 0] <= W) & (uvp[:, 1] <= H)
        good = okv[F].all(1)
        if not good.any():
            continue
        idx = np.nonzero(sel)[0][good]
        taken[idx] = True
        fm = np.zeros(mesh.n_faces, bool)
        fm[idx] = True
        sub = mesh.keep_faces(fm)
        p, _ = v.camera.project(sub.verts.astype(np.float64))
        uv = np.stack([p[:, 0] / W, 1.0 - p[:, 1] / H], 1).astype(np.float32)
        img = Image.fromarray(np.ascontiguousarray(v.image[..., :3]).astype(np.uint8))
        if max(img.size) > max_side:
            s = max_side / max(img.size)
            img = img.resize((round(img.size[0] * s), round(img.size[1] * s)), Image.LANCZOS)
        parts.append((v.id, sub, uv, img))
    # estimated surroundings outside the photo's frame: textured from the estimated canvas they were built from
    for vid, (camb, rgb, (W0, H0)) in getattr(world, "_estimated_canvas", {}).items():
        sel = (mesh.face_view == vid) & (mesh.face_label == LABEL_LAYER) & ~taken
        if not sel.any():
            continue
        cen = mesh.verts[mesh.faces[sel]].mean(1).astype(np.float64)
        pc, zc = camb.project(cen)
        m = (camb.width - W0) / 2
        outside = (pc[:, 0] < m) | (pc[:, 0] > m + W0) | (pc[:, 1] < m) | (pc[:, 1] > m + H0)
        F = mesh.faces[sel]
        p, z = camb.project(mesh.verts.astype(np.float64)[np.unique(F)])
        okv = np.zeros(len(mesh.verts), bool)
        okv[np.unique(F)] = (z > 0) & (p[:, 0] >= 0) & (p[:, 1] >= 0) & (p[:, 0] <= camb.width) & (p[:, 1] <= camb.height)
        good = outside & (zc > 0) & okv[F].all(1)
        if not good.any():
            continue
        idx = np.nonzero(sel)[0][good]
        taken[idx] = True
        fm = np.zeros(mesh.n_faces, bool)
        fm[idx] = True
        sub = mesh.keep_faces(fm)
        pp, _ = camb.project(sub.verts.astype(np.float64))
        uv = np.stack([pp[:, 0] / camb.width, 1.0 - pp[:, 1] / camb.height], 1).astype(np.float32)
        img = Image.fromarray(np.ascontiguousarray(rgb).astype(np.uint8))
        if max(img.size) > max_side:
            s = max_side / max(img.size)
            img = img.resize((round(img.size[0] * s), round(img.size[1] * s)), Image.LANCZOS)
        parts.append((f"{vid}-estimated", sub, uv, img))
    rest = mesh.keep_faces(~taken) if (~taken).any() else MeshData()
    return parts, rest
