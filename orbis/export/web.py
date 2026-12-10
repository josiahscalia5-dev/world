"""Web preview export: compact Gaussian records for the Orbis WebGL2 viewer.

Record layout (32 bytes, little endian) = two RGBA32UI texels per splat:
  float32 x, y, z, pad | half2(4Sxx,4Sxy) half2(4Sxz,4Syy) half2(4Syz,4Szz) | rgba8
Positions/covariances are in the engine's OpenCV world frame (x right, y down, z forward).
The covariance is pre-multiplied by 4 so the fragment falloff exp(-|v|^2) over a +-2 quad is
the exact Gaussian. Large worlds are thinned by keeping every k-th source pixel in x and y
and widening the two tangent axes by k, so surfaces stay closed.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from ..camera import quat_wxyz_to_rotmat
from ..geometry.gaussians import GaussianCloud
from ..world import World


def thin(world: World, max_splats: int) -> tuple[GaussianCloud, int]:
    g = world.gaussians
    k = 1
    while len(g) / (k * k) > max_splats and k < 8:
        k += 1
    if k == 1:
        return g, 1
    widths = {v.id: v.camera.width for v in world.views}
    W = np.array([widths.get(int(i), 1) for i in range(int(g.view_id.max()) + 1)])[g.view_id]
    x, y = g.pix % W, g.pix // W
    keep = (x % k == 0) & (y % k == 0)
    t = g.subset(keep)
    sc = t.scales.copy()
    normal_axis = np.argmin(sc, 1)
    mult = np.full(sc.shape, float(k), np.float32)
    mult[np.arange(len(sc)), normal_axis] = 1.0
    t.scales = sc * mult
    return t, k


def splat_records(g: GaussianCloud) -> np.ndarray:
    n = len(g)
    R = quat_wxyz_to_rotmat(g.quats).astype(np.float32)
    S2 = (g.scales.astype(np.float32) ** 2)
    M = R * S2[:, None, :]
    cov = np.einsum("nij,nkj->nik", M, R) * 4.0
    h = np.stack([cov[:, 0, 0], cov[:, 0, 1], cov[:, 0, 2], cov[:, 1, 1], cov[:, 1, 2], cov[:, 2, 2]], 1)
    h16 = np.clip(h, -65000, 65000).astype(np.float16).view(np.uint16).astype(np.uint32)
    rec = np.zeros((n, 8), np.uint32)
    rec[:, 0:3] = g.means.astype(np.float32).view(np.uint32)
    rec[:, 4] = h16[:, 0] | (h16[:, 1] << 16)
    rec[:, 5] = h16[:, 2] | (h16[:, 3] << 16)
    rec[:, 6] = h16[:, 4] | (h16[:, 5] << 16)
    rgba = np.concatenate([np.clip(g.colors, 0, 1) * 255, np.clip(g.opacities.reshape(-1, 1), 0, 1) * 255], 1)
    rgba = np.round(rgba).astype(np.uint32)
    rec[:, 7] = rgba[:, 0] | (rgba[:, 1] << 8) | (rgba[:, 2] << 16) | (rgba[:, 3] << 24)
    return rec


def _yaw_pitch(c2w: np.ndarray) -> tuple[float, float]:
    f = c2w[:3, 2]
    return math.degrees(math.atan2(f[0], f[2])), math.degrees(math.asin(max(-1.0, min(1.0, -f[1]))))


def export_web(world: World, out_dir, max_splats: int = 1_000_000, tour: list[dict] | None = None,
               presets: list[dict] | None = None, info: dict | None = None) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    g, k = thin(world, max_splats)
    rec = splat_records(g)
    (out / "world.bin").write_bytes(rec.tobytes())
    base = world.views[0].camera
    if presets is None:
        presets = []
        for v in world.views:
            y, p = _yaw_pitch(v.camera.c2w)
            presets.append({"name": f"view {v.id}", "pos": v.camera.center.tolist(), "yaw": y, "pitch": p})
    meta = {"count": int(len(g)), "thin": k, "fov_y": float(base.fov_y), "frame": "opencv",
            "presets": presets, "tour": tour or [], "info": info or {}}
    (out / "world.json").write_text(json.dumps(meta, indent=1, default=float))
    return {"splats": int(len(g)), "thin": k, "bytes": int(rec.nbytes)}
