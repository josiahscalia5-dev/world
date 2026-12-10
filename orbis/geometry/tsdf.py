"""Truncated signed distance fusion (numba) + marching cubes -> coloured mesh.

Used by video-to-world and for watertight-ish interior meshes from many views.
"""

from __future__ import annotations

import numba as nb
import numpy as np

from ..camera import Camera
from ..world import MeshData


@nb.njit(cache=True, parallel=True, fastmath=True)
def _integrate(tsdf, wts, col, origin, vox, w2c, K, depth, rgb, trunc, max_w):
    nx, ny, nz = tsdf.shape
    H, W = depth.shape
    for i in nb.prange(nx):
        for j in range(ny):
            for k in range(nz):
                px = origin[0] + (i + 0.5) * vox
                py = origin[1] + (j + 0.5) * vox
                pz = origin[2] + (k + 0.5) * vox
                cx = w2c[0, 0] * px + w2c[0, 1] * py + w2c[0, 2] * pz + w2c[0, 3]
                cy = w2c[1, 0] * px + w2c[1, 1] * py + w2c[1, 2] * pz + w2c[1, 3]
                cz = w2c[2, 0] * px + w2c[2, 1] * py + w2c[2, 2] * pz + w2c[2, 3]
                if cz <= 1e-3:
                    continue
                u = int(K[0, 0] * cx / cz + K[0, 2])
                v = int(K[1, 1] * cy / cz + K[1, 2])
                if u < 0 or v < 0 or u >= W or v >= H:
                    continue
                d = depth[v, u]
                if not (d > 0) or d == np.inf:
                    continue
                sdf = d - cz
                if sdf < -trunc:
                    continue
                s = min(1.0, sdf / trunc)
                w0 = wts[i, j, k]
                w1 = w0 + 1.0
                tsdf[i, j, k] = (tsdf[i, j, k] * w0 + s) / w1
                for c in range(3):
                    col[i, j, k, c] = (col[i, j, k, c] * w0 + rgb[v, u, c]) / w1
                wts[i, j, k] = min(w1, max_w)


class TSDFVolume:
    def __init__(self, bbox_min, bbox_max, voxel: float, trunc_vox: float = 4.0):
        self.origin = np.asarray(bbox_min, np.float64)
        self.voxel = float(voxel)
        dims = np.ceil((np.asarray(bbox_max) - self.origin) / voxel).astype(int)
        if np.prod(dims) > 400 ** 3:
            raise ValueError(f"TSDF volume too large: {dims}")
        self.tsdf = np.ones(tuple(dims), np.float32)
        self.wts = np.zeros(tuple(dims), np.float32)
        self.col = np.zeros(tuple(dims) + (3,), np.float32)
        self.trunc = trunc_vox * voxel

    @staticmethod
    def auto(points: np.ndarray, max_dim: int = 192, margin: float = 0.05) -> "TSDFVolume":
        lo, hi = np.percentile(points, 0.5, axis=0), np.percentile(points, 99.5, axis=0)
        ext = hi - lo
        lo, hi = lo - margin * ext, hi + margin * ext
        vox = float((hi - lo).max() / max_dim)
        return TSDFVolume(lo, hi, vox)

    def integrate(self, depth: np.ndarray, rgb: np.ndarray, cam: Camera):
        d = np.where(np.isfinite(depth), depth, 0).astype(np.float32)
        c = rgb.astype(np.float32) / (255.0 if rgb.dtype == np.uint8 else 1.0)
        _integrate(self.tsdf, self.wts, self.col, self.origin, self.voxel, cam.w2c, cam.K, d, c, self.trunc, 64.0)

    def extract_mesh(self, min_weight: float = 1.0) -> MeshData:
        from skimage.measure import marching_cubes
        vol = np.where(self.wts >= min_weight, self.tsdf, 1.0)
        if vol.min() > 0 or vol.max() < 0:
            return MeshData()
        verts, faces, _, _ = marching_cubes(vol, level=0.0, mask=self.wts >= min_weight)
        idx = np.clip(np.round(verts - 0.5).astype(int), 0, np.array(vol.shape) - 1)
        colors = self.col[idx[:, 0], idx[:, 1], idx[:, 2]]
        verts = self.origin + (verts + 0.5) * self.voxel
        n = len(faces)
        return MeshData(verts.astype(np.float32), faces[:, ::-1].astype(np.int64).copy(), colors.astype(np.float32),
                        np.zeros(n, np.int32), np.full(n, -1, np.int16))
