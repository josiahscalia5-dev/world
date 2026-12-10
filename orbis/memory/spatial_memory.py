"""Spatial memory: a sparse voxel map of what is occupied, observed-free, or unknown.

It is what lets the agent *reason about space* rather than about images:
  * ``integrate`` fuses each posed RGB-D view (occupancy from surface points and
    free space by carving along camera rays, including sky rays).
  * ``reveal_fraction`` predicts how much unseen space a candidate camera would show.
    The planner uses it for next-best-view selection while keeping enough overlap
    with known geometry for robust alignment.
  * ``check_path`` finds camera-path collisions with known geometry.
  * ``anchors`` store labelled 3D boxes (e.g. "sofa") produced by perception, so later
    edits ("move the sofa") resolve to space, not pixels.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..camera import Camera

UNKNOWN, FREE, OCC = 0, 1, 2
_OFF = 1 << 20  # voxel index offset for key packing (supports +-1M voxels per axis)


def _pack(ijk: np.ndarray) -> np.ndarray:
    ijk = ijk.astype(np.int64) + _OFF
    return (ijk[:, 0] << 42) | (ijk[:, 1] << 21) | ijk[:, 2]


def _unpack(keys: np.ndarray) -> np.ndarray:
    m = (1 << 21) - 1
    return np.stack([(keys >> 42) & m, (keys >> 21) & m, keys & m], 1) - _OFF


class SpatialMemory:
    def __init__(self, voxel: float = 0.1, far: float = 30.0):
        self.voxel = float(voxel)
        self.far = float(far)
        self.keys = np.zeros(0, np.int64)  # sorted
        self.occ = np.zeros(0, np.int32)
        self.free = np.zeros(0, np.int32)
        self.color = np.zeros((0, 3), np.float32)
        self.anchors: dict[str, list[dict]] = {}
        self.view_poses: list[dict] = []

    # ---- core map ops ------------------------------------------------------------------
    def _add(self, keys: np.ndarray, occ: np.ndarray, free: np.ndarray, col: np.ndarray | None = None):
        if not len(keys):
            return
        uk, inv = np.unique(keys, return_inverse=True)
        o = np.bincount(inv, weights=occ, minlength=len(uk)).astype(np.int32)
        f = np.bincount(inv, weights=free, minlength=len(uk)).astype(np.int32)
        c = np.zeros((len(uk), 3), np.float32)
        if col is not None:
            for k in range(3):
                c[:, k] = np.bincount(inv, weights=col[:, k] * occ, minlength=len(uk))
        allk = np.union1d(self.keys, uk)
        no = np.zeros(len(allk), np.int32)
        nf = np.zeros(len(allk), np.int32)
        nc = np.zeros((len(allk), 3), np.float32)
        i_old = np.searchsorted(allk, self.keys)
        no[i_old] += self.occ
        nf[i_old] += self.free
        nc[i_old] += self.color * self.occ[:, None]
        i_new = np.searchsorted(allk, uk)
        no[i_new] += o
        nf[i_new] += f
        nc[i_new] += c
        self.keys, self.occ, self.free = allk, no, nf
        self.color = nc / np.maximum(no, 1)[:, None]

    def to_keys(self, pts: np.ndarray) -> np.ndarray:
        return _pack(np.floor(pts / self.voxel))

    def state(self, pts: np.ndarray) -> np.ndarray:
        k = self.to_keys(pts)
        i = np.searchsorted(self.keys, k)
        i = np.clip(i, 0, max(len(self.keys) - 1, 0))
        s = np.zeros(len(pts), np.int8)
        if not len(self.keys):
            return s
        hit = self.keys[i] == k
        occ = hit & (self.occ[i] > 0)
        # occupancy wins unless the cell was carved free many more times (noise)
        occ &= ~(self.free[i] > 4 * self.occ[i])
        s[hit & ~occ & (self.free[i] > 0)] = FREE
        s[occ] = OCC
        return s

    def integrate(self, depth: np.ndarray, valid: np.ndarray, cam: Camera, image: np.ndarray | None = None,
                  stride: int = 4, sky: np.ndarray | None = None, max_samples_per_ray: int = 400):
        H, W = depth.shape
        ys, xs = np.mgrid[0:H:stride, 0:W:stride]
        d = depth[ys, xs]
        v = valid[ys, xs] & np.isfinite(d)
        rays = cam.pixel_rays()[ys, xs]
        o = cam.center
        # occupied: surface points
        zdir = rays @ cam.forward  # cos between ray and optical axis: range = z / cos
        rng = np.where(v, d / np.maximum(zdir, 1e-6), 0)
        pts = o + rays[v] * rng[v][:, None]
        col = None
        if image is not None:
            col = image[ys, xs][v].astype(np.float32) / 255.0
        k_occ = self.to_keys(pts)
        # free: carve along rays up to 1 voxel before the surface (or to `far` for sky)
        sky_m = (~v) if sky is None else sky[ys, xs]
        lim = np.where(v, rng - 1.5 * self.voxel, np.where(sky_m, self.far, 0.0))
        r = rays.reshape(-1, 3)
        lim = lim.reshape(-1)
        steps = np.arange(0.5, max_samples_per_ray) * self.voxel
        fk = []
        for chunk in range(0, len(r), 4096):
            rr, ll = r[chunk:chunk + 4096], lim[chunk:chunk + 4096]
            t = steps[None, :]
            m = t < ll[:, None]
            p = o + rr[:, None, :] * t[..., None]
            fk.append(self.to_keys(p[m]))
        k_free = np.unique(np.concatenate(fk)) if fk else np.zeros(0, np.int64)
        self._add(np.concatenate([k_occ, k_free]),
                  np.concatenate([np.ones(len(k_occ)), np.zeros(len(k_free))]),
                  np.concatenate([np.zeros(len(k_occ)), np.ones(len(k_free))]),
                  None if col is None else np.concatenate([col, np.zeros((len(k_free), 3), np.float32)]))
        self.view_poses.append({"c2w": cam.c2w.tolist(), "fov_x": cam.fov_x})

    # ---- reasoning queries ---------------------------------------------------------------
    def reveal_fraction(self, cam: Camera, stride: int = 16, max_range: float | None = None) -> dict:
        """Fraction of a candidate view's rays whose first non-free cell is UNKNOWN.

        reveal = new content the view would show; overlap = rays that hit known surfaces
        (needed for alignment of newly generated geometry).
        """
        rays = cam.pixel_rays()[::stride, ::stride].reshape(-1, 3)
        R = max_range or self.far
        t = np.arange(0.5, R / self.voxel) * self.voxel
        p = cam.center + rays[:, None, :] * t[None, :, None]
        s = self.state(p.reshape(-1, 3)).reshape(len(rays), len(t))
        nonfree = s != FREE
        first = np.where(nonfree.any(1), nonfree.argmax(1), len(t) - 1)
        # carving stops ~1.5 voxels before a surface, so a thin unknown shell precedes every
        # observed surface: look a few cells ahead before declaring the space unexplored
        ahead = np.stack([s[np.arange(len(rays)), np.minimum(first + k, len(t) - 1)] for k in range(4)], 1)
        hit_occ = (ahead == OCC).any(1) & nonfree.any(1)
        hit_unknown = nonfree.any(1) & ~hit_occ
        return {"reveal": float(hit_unknown.mean()), "overlap": float(hit_occ.mean()),
                "open": float((~nonfree.any(1)).mean())}

    def next_best_view(self, candidates: list[Camera], min_overlap: float = 0.3) -> tuple[int, list[dict]]:
        scores = [self.reveal_fraction(c) for c in candidates]
        best, best_val = -1, -1.0
        for i, s in enumerate(scores):
            if s["overlap"] < min_overlap:
                continue
            if s["reveal"] > best_val:
                best, best_val = i, s["reveal"]
        return best, scores

    def check_path(self, cams: list[Camera], radius: float = 0.2) -> list[int]:
        """Indices of path samples whose camera centre is within `radius` of occupied space."""
        offs = np.array([[dx, dy, dz] for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)]) * radius
        bad = []
        for i, c in enumerate(cams):
            if (self.state(c.center + offs) == OCC).any():
                bad.append(i)
        return bad

    def occupied_points(self):
        m = self.occ > 0
        return (_unpack(self.keys[m]) + 0.5) * self.voxel, self.color[m]

    def stats(self) -> dict:
        occ = int((self.occ > 0).sum())
        return {"voxel": self.voxel, "cells": int(len(self.keys)), "occupied": occ,
                "free": int(((self.occ == 0) & (self.free > 0)).sum()), "views": len(self.view_poses),
                "anchors": {k: len(v) for k, v in self.anchors.items()}}

    def add_anchor(self, label: str, pts: np.ndarray, score: float, view_id: int):
        if not len(pts):
            return None
        lo, hi = np.percentile(pts, 2, axis=0), np.percentile(pts, 98, axis=0)
        a = {"min": lo.tolist(), "max": hi.tolist(), "centroid": np.median(pts, 0).tolist(), "score": float(score),
             "view_id": int(view_id), "n_points": int(len(pts))}
        self.anchors.setdefault(label, []).append(a)
        return a

    # ---- persistence ---------------------------------------------------------------------
    def save(self, path):
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p / "voxels.npz", keys=self.keys, occ=self.occ, free=self.free, color=self.color)
        (p / "memory.json").write_text(json.dumps({"voxel": self.voxel, "far": self.far, "anchors": self.anchors,
                                                   "view_poses": self.view_poses}))

    @staticmethod
    def load(path) -> "SpatialMemory":
        p = Path(path)
        d = json.loads((p / "memory.json").read_text())
        m = SpatialMemory(d["voxel"], d["far"])
        z = np.load(p / "voxels.npz")
        m.keys, m.occ, m.free, m.color = z["keys"], z["occ"], z["free"], z["color"]
        m.anchors, m.view_poses = d["anchors"], d["view_poses"]
        return m
