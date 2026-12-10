"""Mesh diagnostics and automatic geometry repair (all permissively licensed deps)."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from ..world import MeshData


def _edges(faces):
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    return np.sort(e, axis=1)


def face_components(faces: np.ndarray, n_verts: int):
    """Connected components of faces (connected through shared edges/vertices)."""
    ncomp, lab_v = connected_components(_vert_graph(faces, n_verts), directed=False)
    return ncomp, lab_v[faces[:, 0]]


def _vert_graph(faces, n):
    e = _edges(faces)
    return sp.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))


def mesh_stats(m: MeshData) -> dict:
    if m.n_faces == 0:
        return {"faces": 0, "verts": 0}
    V, F = m.verts.astype(np.float64), m.faces
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    e = _edges(F)
    ue, cnt = np.unique(e, axis=0, return_counts=True)
    ncomp, flab = face_components(F, len(V))
    comp_sizes = np.bincount(flab)
    L = np.stack([np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1), np.linalg.norm(a - c, axis=1)], 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        aspect = L.max(1) / np.maximum(L.min(1), 1e-12)
    return {
        "verts": int(len(V)),
        "faces": int(len(F)),
        "surface_area": float(area.sum()),
        "degenerate_faces": int((area < 1e-12).sum()),
        "components": int(ncomp),
        "largest_component_frac": float(comp_sizes.max() / len(F)),
        "small_components_lt100": int((comp_sizes < 100).sum()),
        "boundary_edges": int((cnt == 1).sum()),
        "nonmanifold_edges": int((cnt > 2).sum()),
        "watertight": bool((cnt == 2).all()),
        "sliver_faces_aspect_gt20": int((aspect > 20).sum()),
        "bbox_min": V.min(0).tolist(),
        "bbox_max": V.max(0).tolist(),
    }


def repair_mesh(m: MeshData, min_component_faces: int = 50, max_aspect: float = 25.0,
                max_edge_rel: float | None = 8.0, weld_tol: float = 0.0) -> tuple[MeshData, dict]:
    """Remove degenerate/duplicate/sliver/stretched faces, tiny floating components and
    unreferenced vertices. Optionally weld coincident vertices. Returns (mesh, report)."""
    rep = {"faces_in": m.n_faces}
    if m.n_faces == 0:
        return m, rep
    V, F = m.verts.astype(np.float64), m.faces
    if weld_tol > 0:
        q = np.round(V / weld_tol).astype(np.int64)
        _, first, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
        F = inv.reshape(-1)[F]
        m = MeshData(m.verts[first], F, m.colors[first], m.face_view, m.face_label)
        V = m.verts.astype(np.float64)
        rep["welded_verts"] = int(len(q) - len(first))
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    L = np.stack([np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1), np.linalg.norm(a - c, axis=1)], 1)
    keep = (area > 1e-14) & (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])
    rep["removed_degenerate"] = int((~keep).sum())
    with np.errstate(divide="ignore", invalid="ignore"):
        aspect = L.max(1) / np.maximum(L.min(1), 1e-12)
    sl = keep & (aspect > max_aspect)
    rep["removed_slivers"] = int(sl.sum())
    keep &= ~sl
    if max_edge_rel is not None:
        # stretched faces: longest edge, relative to the face's distance from the world
        # origin (depth-derived meshes get coarser with distance), far above the median
        dist = np.linalg.norm((a + b + c) / 3, axis=1)
        medrel = np.median((L.max(1) / np.maximum(dist, 1e-9))[keep]) if keep.any() else 0
        st = keep & ((L.max(1) / np.maximum(dist, 1e-9)) > max_edge_rel * medrel)
        rep["removed_stretched"] = int(st.sum())
        keep &= ~st
    # duplicate faces
    sf = np.sort(F, axis=1)
    _, first = np.unique(sf, axis=0, return_index=True)
    dup = np.ones(len(F), bool)
    dup[first] = False
    rep["removed_duplicates"] = int((dup & keep).sum())
    keep &= ~dup
    m2 = m.keep_faces(keep)
    if m2.n_faces and min_component_faces > 0:
        ncomp, flab = face_components(m2.faces, len(m2.verts))
        sizes = np.bincount(flab)
        small = sizes[flab] < min_component_faces
        rep["removed_small_component_faces"] = int(small.sum())
        rep["removed_components"] = int((sizes < min_component_faces).sum())
        m2 = m2.keep_faces(~small)
    rep["faces_out"] = m2.n_faces
    return m2, rep


def decimate(m: MeshData, target_reduction: float = 0.7) -> MeshData:
    """Quadric decimation (fast-simplification, MIT); colours re-sampled from nearest vertex."""
    import fast_simplification
    from scipy.spatial import cKDTree
    if m.n_faces < 1000:
        return m
    V2, F2 = fast_simplification.simplify(m.verts.astype(np.float32), m.faces.astype(np.int32), target_reduction=target_reduction)
    tree = cKDTree(m.verts)
    _, nn = tree.query(V2)
    # face attributes: inherit from the nearest original vertex's first face
    vf = np.full(len(m.verts), 0, np.int64)
    vf[m.faces[:, 0]] = np.arange(m.n_faces)
    fv = m.face_view[vf[nn[F2[:, 0]]]] if m.n_faces else np.zeros(len(F2), np.int32)
    fl = m.face_label[vf[nn[F2[:, 0]]]] if m.n_faces else np.zeros(len(F2), np.int16)
    return MeshData(V2.astype(np.float32), F2.astype(np.int64), m.colors[nn], fv, fl)
