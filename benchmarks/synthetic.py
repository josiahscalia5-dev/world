"""Procedural ground-truth scenes for measurable benchmarking.

A textured room (walls, floor, ceiling, furniture blocks) is built as a vertex-coloured
mesh with multi-scale noise textures, then rendered with orbis' rasterizer along a camera
path. This gives frames with exact poses, intrinsics and depth, so reconstruction quality
(pose error, depth error, Chamfer distance, F-score, novel-view PSNR) can be measured.
Everything is generated here; no external data is used.
"""

from __future__ import annotations

import numpy as np

from orbis.camera import Camera, look_at
from orbis.geometry.raster import render_mesh
from orbis.world import MeshData


def _noise(h, w, rng, octaves=5):
    out = np.zeros((h, w, 3))
    for o in range(octaves):
        s = 2 ** (o + 2)
        g = rng.random((s + 1, s + 1, 3))
        ys = np.linspace(0, s, h)
        xs = np.linspace(0, s, w)
        y0 = np.floor(ys).astype(int).clip(0, s - 1)
        x0 = np.floor(xs).astype(int).clip(0, s - 1)
        fy = (ys - y0)[:, None, None]
        fx = (xs - x0)[None, :, None]
        a = g[y0][:, x0]
        b = g[y0][:, x0 + 1]
        c = g[y0 + 1][:, x0]
        d = g[y0 + 1][:, x0 + 1]
        out += ((a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy) / (1.6 ** o)
    out -= out.min()
    return out / out.max()


def _quad(p0, du, dv, nu, nv, base, rng):
    """Subdivided textured quad p0 + s*du + t*dv."""
    s, t = np.meshgrid(np.linspace(0, 1, nu), np.linspace(0, 1, nv))
    V = p0 + s[..., None] * du + t[..., None] * dv
    tex = _noise(nv, nu, rng)
    C = np.clip(0.35 * tex + 0.65 * np.asarray(base) * (0.6 + 0.8 * tex[..., :1]), 0, 1)
    idx = np.arange(nu * nv).reshape(nv, nu)
    a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:]
    F = np.concatenate([np.stack([a, c, b], -1).reshape(-1, 3), np.stack([b, c, d], -1).reshape(-1, 3)])
    return V.reshape(-1, 3), F, C.reshape(-1, 3)


def _box(lo, hi, base, rng, res=40):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    e = hi - lo
    X, Y, Z = np.eye(3)
    faces = [
        (lo, X * e[0], Y * e[1]), (lo + Z * e[2], Y * e[1], X * e[0]),
        (lo, Y * e[1], Z * e[2]), (lo + X * e[0], Z * e[2], Y * e[1]),
        (lo, Z * e[2], X * e[0]), (lo + Y * e[1], X * e[0], Z * e[2]),
    ]
    return [_quad(p, du, dv, res, res, base, rng) for p, du, dv in faces]


def make_room(seed: int = 0, size=(6.0, 3.0, 7.0)) -> MeshData:
    """Room in the OpenCV-style world frame: y down, floor at y=+1.5, camera near origin."""
    rng = np.random.default_rng(seed)
    W, H, D = size
    x0, x1, y0, y1, z0, z1 = -W / 2, W / 2, -H / 2, H / 2, -D / 2, D / 2
    parts = [
        _quad(np.array([x0, y1, z0]), np.array([W, 0, 0]), np.array([0, 0, D]), 180, 210, (0.55, 0.38, 0.22), rng),  # floor
        _quad(np.array([x0, y0, z0]), np.array([0, 0, D]), np.array([W, 0, 0]), 120, 140, (0.9, 0.9, 0.85), rng),  # ceiling
        _quad(np.array([x0, y0, z1]), np.array([W, 0, 0]), np.array([0, H, 0]), 180, 90, (0.7, 0.75, 0.85), rng),  # far wall
        _quad(np.array([x0, y0, z0]), np.array([0, H, 0]), np.array([W, 0, 0]), 90, 180, (0.85, 0.7, 0.6), rng),  # back wall
        _quad(np.array([x0, y0, z0]), np.array([0, 0, D]), np.array([0, H, 0]), 210, 90, (0.6, 0.8, 0.65), rng),  # left
        _quad(np.array([x1, y0, z0]), np.array([0, H, 0]), np.array([0, 0, D]), 90, 210, (0.8, 0.8, 0.55), rng),  # right
    ]
    parts += _box([-2.2, 0.6, 1.5], [-0.8, 1.5, 2.6], (0.3, 0.35, 0.6), rng)  # sofa block
    parts += _box([0.6, 0.9, 0.8], [1.6, 1.5, 1.6], (0.6, 0.3, 0.2), rng)  # table
    parts += _box([1.9, -0.6, 2.6], [2.6, 1.5, 3.3], (0.4, 0.55, 0.3), rng)  # cabinet
    V, F, C = [], [], []
    off = 0
    for v, f, c in parts:
        V.append(v); F.append(f + off); C.append(c); off += len(v)
    V, F, C = np.concatenate(V), np.concatenate(F), np.concatenate(C)
    n = len(F)
    return MeshData(V.astype(np.float32), F.astype(np.int64), C.astype(np.float32), np.zeros(n, np.int32), np.full(n, -1, np.int16))


def camera_track(n: int = 24, width: int = 480, height: int = 360, fov_x: float = 70.0) -> list[Camera]:
    """Hand-held style walk: move sideways and forward while panning (parallax for SfM)."""
    cams = []
    for i, t in enumerate(np.linspace(0, 1, n)):
        eye = np.array([-1.2 + 2.0 * t, 0.1 * np.sin(6 * t), -2.0 + 1.0 * t])
        tgt = np.array([-1.5 + 3.0 * t, 0.5, 2.5])
        cams.append(Camera.from_fov(fov_x, width, height, look_at(eye, tgt)))
    return cams


def render_sequence(mesh: MeshData, cams: list[Camera]):
    frames, depths = [], []
    for c in cams:
        rgb, d, mask, _ = render_mesh(mesh.verts, mesh.faces, mesh.colors, c)
        frames.append((np.clip(rgb, 0, 1) * 255).astype(np.uint8))
        depths.append(np.where(mask, d, np.inf))
    return frames, depths
