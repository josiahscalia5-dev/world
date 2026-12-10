"""Navigation grid from a world mesh.

The mesh is sampled densely, samples are binned into a square grid on the ground plane, and each cell gets:
  * a floor height: the lowest near-horizontal surface in the cell that has enough samples (one stray fragment
    below the floor does not count);
  * clearance: nothing else in the cell between ``floor + step_height`` and ``floor + agent_height``;
  * agent radius: cells closer than ``agent_radius`` to a non-walkable cell are removed.
Cells are connected when they are 8-neighbours and their floors differ by at most ``step_height``. The largest
connected region is where an explorer can walk; the spawn point is the walkable cell nearest the first camera.

Frames: inputs are in the world frame (OpenCV, first camera; "up" is -Y unless estimated otherwise). Height is
measured along ``up``. ``to_gltf`` converts points to the exported Y-up frame.
"""

from __future__ import annotations

import heapq
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

LABEL_SKY = 1
_NEIGH = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def _face_geometry(verts, faces):
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    cr = np.cross(v1 - v0, v2 - v0)
    area2 = np.linalg.norm(cr, axis=1)
    n = cr / np.maximum(area2[:, None], 1e-12)
    return v0, v1, v2, n, 0.5 * area2


def estimate_up(verts, faces, prior=(0.0, -1.0, 0.0), max_deg: float = 30.0, iters: int = 3) -> np.ndarray:
    """Refines the up direction from the area-weighted normals of floor-like faces near ``prior``.

    Face winding from depth meshes is not consistent, so normals are flipped towards ``prior`` first. Returns
    ``prior`` unchanged when too little near-horizontal area exists to refine it.
    """
    verts, faces = np.asarray(verts, np.float64), np.asarray(faces, np.int64)
    up = np.asarray(prior, float) / np.linalg.norm(prior)
    if not len(faces):
        return up
    _, _, _, n, area = _face_geometry(verts, faces)
    for _ in range(iters):
        nn = np.where((n @ up)[:, None] < 0, -n, n)
        sel = nn @ up > np.cos(np.radians(max_deg))
        if area[sel].sum() < 0.05 * area.sum():
            return np.asarray(prior, float) / np.linalg.norm(prior)
        m = (nn[sel] * area[sel, None]).sum(0)
        up = m / np.linalg.norm(m)
    return up


def _basis(up):
    up = np.asarray(up, float) / np.linalg.norm(up)
    a = np.array([1.0, 0, 0]) if abs(up[0]) < 0.9 else np.array([0, 0, 1.0])
    e1 = np.cross(up, a)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)
    return e1, e2, up


def sample_mesh(verts, faces, spacing: float, max_per_face: int = 4096):
    """Points on every face, no further apart than about ``spacing``; returns (points, face index)."""
    v0, v1, v2, _, area = _face_geometry(verts, faces)
    edge = np.maximum.reduce([np.linalg.norm(v1 - v0, axis=1), np.linalg.norm(v2 - v1, axis=1),
                              np.linalg.norm(v0 - v2, axis=1)])
    k = np.clip(np.ceil(edge / spacing).astype(np.int64), 1, int(np.sqrt(2 * max_per_face)))
    pts, idx = [], []
    for kk in np.unique(k):
        fi = np.nonzero(k == kk)[0]
        # triangular lattice of barycentric coordinates with kk subdivisions per edge
        i, j = np.meshgrid(np.arange(kk + 1), np.arange(kk + 1), indexing="ij")
        keep = i + j <= kk
        a, b = (i[keep] / kk), (j[keep] / kk)
        c = 1 - a - b
        p = (v0[fi, None] * a[None, :, None] + v1[fi, None] * b[None, :, None] + v2[fi, None] * c[None, :, None])
        pts.append(p.reshape(-1, 3))
        idx.append(np.repeat(fi, len(a)))
    if not pts:
        return np.zeros((0, 3)), np.zeros(0, np.int64)
    return np.concatenate(pts), np.concatenate(idx)


@dataclass
class NavGrid:
    cell: float
    origin: np.ndarray            # world point of cell (0, 0)'s centre at height 0
    e1: np.ndarray                # ground axis for grid index i
    e2: np.ndarray                # ground axis for grid index j
    up: np.ndarray
    floor: np.ndarray             # (ni, nj) floor height along up, nan where none
    walkable: np.ndarray          # (ni, nj) bool, after clearance and agent radius
    region: np.ndarray            # (ni, nj) int, -1 where not walkable; 0 is the largest region
    params: dict = field(default_factory=dict)
    spawn: tuple | None = None    # (i, j)

    # ---- coordinates --------------------------------------------------------------------
    def cell_of(self, p) -> tuple[int, int]:
        d = np.asarray(p, float) - self.origin
        return int(np.round(d @ self.e1 / self.cell)), int(np.round(d @ self.e2 / self.cell))

    def point_of(self, i: int, j: int) -> np.ndarray:
        h = self.floor[i, j]
        return self.origin + self.cell * (i * self.e1 + j * self.e2) + (0.0 if np.isnan(h) else h) * self.up

    def inside(self, i, j) -> bool:
        return 0 <= i < self.floor.shape[0] and 0 <= j < self.floor.shape[1]

    def nearest_walkable(self, p, region: int | None = 0) -> tuple[int, int] | None:
        ok = self.walkable if region is None else self.region == region
        if not ok.any():
            return None
        i0, j0 = self.cell_of(p)
        ii, jj = np.nonzero(ok)
        k = int(np.argmin((ii - i0) ** 2 + (jj - j0) ** 2))
        return int(ii[k]), int(jj[k])

    # ---- queries ----------------------------------------------------------------------------
    def stats(self) -> dict:
        regions = self.region[self.region >= 0]
        sizes = np.bincount(regions) if regions.size else np.zeros(0, int)
        return {"cells": int(self.floor.size), "floor_cells": int(np.isfinite(self.floor).sum()),
                "walkable_cells": int(self.walkable.sum()),
                "walkable_area_m2": round(float(self.walkable.sum()) * self.cell ** 2, 3),
                "main_region_area_m2": round(float(sizes[0]) * self.cell ** 2, 3) if sizes.size else 0.0,
                "regions": int(sizes.size), "spawn": list(self.spawn) if self.spawn else None}

    def find_path(self, start, goal, smooth: bool = True) -> list[np.ndarray] | None:
        """A* over walkable cells (8-connected, step limit). Returns world points on the floor, or None."""
        s = self.nearest_walkable(start, None)
        g = self.nearest_walkable(goal, None)
        if s is None or g is None or self.region[s] != self.region[g]:
            return None
        step = self.params["step_height"]
        open_ = [(0.0, s)]
        came = {s: None}
        cost = {s: 0.0}
        while open_:
            _, cur = heapq.heappop(open_)
            if cur == g:
                break
            for di, dj in _NEIGH:
                nb = (cur[0] + di, cur[1] + dj)
                if not self.inside(*nb) or not self.walkable[nb]:
                    continue
                if abs(self.floor[nb] - self.floor[cur]) > step:
                    continue
                if di and dj and not (self.walkable[cur[0] + di, cur[1]] and self.walkable[cur[0], cur[1] + dj]):
                    continue  # do not cut corners past an obstacle
                c = cost[cur] + (1.41421356 if di and dj else 1.0)
                if c < cost.get(nb, np.inf):
                    cost[nb] = c
                    came[nb] = cur
                    heapq.heappush(open_, (c + float(np.hypot(nb[0] - g[0], nb[1] - g[1])), nb))
        if g not in came:
            return None
        cells = [g]
        while came[cells[-1]] is not None:
            cells.append(came[cells[-1]])
        cells.reverse()
        if smooth:
            cells = self._smooth(cells)
        return [self.point_of(*c) for c in cells]

    def _line_clear(self, a, b) -> bool:
        n = int(max(abs(b[0] - a[0]), abs(b[1] - a[1]))) * 4 + 1
        prev = None
        for t in np.linspace(0, 1, n + 1):
            c = (int(round(a[0] + (b[0] - a[0]) * t)), int(round(a[1] + (b[1] - a[1]) * t)))
            if not self.walkable[c]:
                return False
            if prev is not None and abs(self.floor[c] - self.floor[prev]) > self.params["step_height"]:
                return False
            prev = c
        return True

    def _smooth(self, cells):
        out, k = [cells[0]], 0
        while k < len(cells) - 1:
            far = k + 1
            for m in range(len(cells) - 1, k, -1):
                if self._line_clear(cells[k], cells[m]):
                    far = m
                    break
            out.append(cells[far])
            k = far
        return out

    # ---- export -------------------------------------------------------------------------------
    @staticmethod
    def to_gltf(p) -> np.ndarray:
        return np.asarray(p, float) * np.array([1.0, -1.0, -1.0])

    def to_dict(self) -> dict:
        fl = np.where(np.isfinite(self.floor), np.round(self.floor, 3), None)
        return {"format": "orbis-navgrid/1", "frame": "world_opencv", "cell": self.cell,
                "origin": self.origin.round(5).tolist(), "e1": self.e1.round(6).tolist(),
                "e2": self.e2.round(6).tolist(), "up": self.up.round(6).tolist(),
                "shape": list(self.floor.shape), "params": self.params,
                "spawn_world": self.point_of(*self.spawn).round(4).tolist() if self.spawn else None,
                "spawn_gltf": self.to_gltf(self.point_of(*self.spawn)).round(4).tolist() if self.spawn else None,
                "stats": self.stats(), "floor": fl.tolist(), "region": self.region.tolist()}

    def save(self, path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), separators=(",", ":")))

    @staticmethod
    def load(path) -> "NavGrid":
        d = json.loads(Path(path).read_text())
        floor = np.array([[np.nan if v is None else v for v in row] for row in d["floor"]], float)
        region = np.array(d["region"], int)
        g = NavGrid(d["cell"], np.array(d["origin"]), np.array(d["e1"]), np.array(d["e2"]), np.array(d["up"]),
                    floor, region >= 0, region, d["params"], tuple(d["stats"]["spawn"]) if d["stats"]["spawn"] else None)
        return g


def _erode(mask: np.ndarray, r_cells: int) -> np.ndarray:
    if r_cells <= 0:
        return mask
    out = mask.copy()
    p = np.pad(mask, r_cells, constant_values=False)
    ni, nj = mask.shape
    for di in range(-r_cells, r_cells + 1):
        for dj in range(-r_cells, r_cells + 1):
            if di * di + dj * dj <= r_cells * r_cells:
                out &= p[r_cells + di: r_cells + di + ni, r_cells + dj: r_cells + dj + nj]
    return out


def _regions(walkable, floor, step):
    region = np.full(walkable.shape, -1, int)
    comps = []
    for start in zip(*np.nonzero(walkable)):
        if region[start] != -1:
            continue
        lab = len(comps)
        region[start] = lab
        stack, members = [start], [start]
        while stack:
            ci, cj = stack.pop()
            for di, dj in _NEIGH:
                ni_, nj_ = ci + di, cj + dj
                if 0 <= ni_ < walkable.shape[0] and 0 <= nj_ < walkable.shape[1] and walkable[ni_, nj_] \
                        and region[ni_, nj_] == -1 and abs(floor[ni_, nj_] - floor[ci, cj]) <= step:
                    region[ni_, nj_] = lab
                    stack.append((ni_, nj_))
                    members.append((ni_, nj_))
        comps.append(len(members))
    # relabel so 0 is the largest region
    order = np.argsort(comps)[::-1]
    remap = np.full(len(comps) + 1, -1)
    remap[order] = np.arange(len(comps))
    out = np.where(region >= 0, remap[region], -1)
    return out


def build_navgrid(verts, faces, face_label=None, up=None, cell: float = 0.1, max_slope_deg: float = 30.0,
                  agent_height: float = 1.6, agent_radius: float = 0.25, step_height: float = 0.25,
                  min_support: int = 3, spawn_near=(0.0, 0.0, 0.0), max_floor_above_spawn: float = 0.3,
                  max_cells: int = 4_000_000) -> NavGrid:
    """Builds the grid. ``up=None`` estimates it from the mesh starting from the world's -Y.

    ``spawn_near`` is the capture position (the first camera is the world origin). Surfaces higher than
    ``max_floor_above_spawn`` above it are never floors (the top of a ceiling or a wall is not walkable), and the
    main region (index 0) is the one under it; the other regions follow by size.
    """
    verts = np.asarray(verts, np.float64)
    faces = np.asarray(faces, np.int64)
    if face_label is not None and len(face_label) == len(faces):
        faces = faces[np.asarray(face_label) != LABEL_SKY]  # the sky dome is not walkable or an obstacle
    if not len(faces):
        raise ValueError("the mesh has no faces to navigate")
    up = estimate_up(verts, faces) if up is None else np.asarray(up, float) / np.linalg.norm(up)
    e1, e2, up = _basis(up)
    pts, fidx = sample_mesh(verts, faces, cell / 2)
    _, _, _, n, _ = _face_geometry(verts, faces)
    horiz = np.abs(n[fidx] @ up) >= np.cos(np.radians(max_slope_deg))
    u, v, h = pts @ e1, pts @ e2, pts @ up
    i = np.round((u - u.min()) / cell).astype(np.int64)
    j = np.round((v - v.min()) / cell).astype(np.int64)
    ni, nj = int(i.max()) + 1, int(j.max()) + 1
    if ni * nj > max_cells:
        raise ValueError(f"grid of {ni}x{nj} cells is too large; use a larger cell size")
    origin = u.min() * e1 + v.min() * e2
    h_cap = float(np.asarray(spawn_near, float) @ up) + max_floor_above_spawn

    floor = np.full((ni, nj), np.nan)
    key = i * nj + j
    order = np.lexsort((h, key))
    key_s, h_s, hz_s = key[order], h[order], horiz[order]
    starts = np.r_[0, np.nonzero(np.diff(key_s))[0] + 1]
    ends = np.r_[starts[1:], len(key_s)]
    tol = step_height / 2
    for a, b in zip(starts, ends):
        hh, hz = h_s[a:b], hz_s[a:b]
        cand = hh[hz & (hh <= h_cap)]
        # supported horizontal layers from the lowest up; the floor is the lowest one with head room. A stray
        # fragment below the real floor has the floor above it, so it is skipped; under a table the floor has
        # no head room and the table top becomes the (separate, unreachable) surface.
        c0 = 0
        while c0 < len(cand):
            layer = np.abs(cand - cand[c0]) <= tol
            if np.count_nonzero(layer) >= min_support:
                f = float(np.median(cand[layer]))
                if not np.any((hh > f + step_height) & (hh < f + agent_height)):
                    floor[divmod(int(key_s[a]), nj)] = f
                    break
            nxt = np.nonzero(cand > cand[c0] + tol)[0]
            c0 = int(nxt[0]) if len(nxt) else len(cand)

    walk = np.isfinite(floor)
    # agent radius: keep away from anything not in the same step-connected region (walls, holes, drops, tables)
    region = _regions(walk, floor, step_height)
    r_cells = int(round(agent_radius / cell))
    if r_cells > 0:
        keep = np.zeros_like(walk)
        for r in range(int(region.max()) + 1):
            keep |= _erode(region == r, r_cells)
        walk = keep
        region = _regions(walk, floor, step_height)
    params = {"cell": cell, "max_slope_deg": max_slope_deg, "agent_height": agent_height,
              "agent_radius": agent_radius, "step_height": step_height, "min_support": min_support,
              "max_floor_above_spawn": max_floor_above_spawn}
    g = NavGrid(cell, origin, e1, e2, up, floor, walk, region, params)
    start = g.nearest_walkable(spawn_near, None)
    if start is not None and region[start] != 0:  # make the region under the capture position region 0
        r0 = region[start]
        region = np.where(region == r0, -2, region)
        region = np.where((region >= 0) & (region < r0), region + 1, region)
        region[region == -2] = 0
        g.region = region
    g.spawn = start
    return g


def load_world_mesh(world_dir) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Reads ``mesh.npz`` from a saved world folder without loading the rest of the world."""
    z = np.load(Path(world_dir) / "mesh.npz")
    return z["verts"], z["faces"], (z["face_label"] if "face_label" in z.files else None)
