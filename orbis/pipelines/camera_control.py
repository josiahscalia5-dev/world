"""Camera control: build camera paths, check them against spatial memory for collisions,
and render fly-through videos of the world with the Gaussian splat renderer."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..camera import CameraPath, yaw_pitch_pose
from ..geometry.raster import render_gaussians
from ..world import World


def make_path(world: World, kind: str = "look-around", yaw_span: float = 90.0, distance: float = 0.5) -> CameraPath:
    c0 = world.views[0].camera
    o = c0.center
    if kind == "look-around":
        keys = [c0.c2w @ yaw_pitch_pose([0, 0, 0], y, 0) for y in np.linspace(-yaw_span / 2, yaw_span / 2, 5)]
    elif kind == "dolly":
        keys = []
        for t in np.linspace(0, 1, 4):
            M = c0.c2w.copy()
            M[:3, 3] = o + c0.forward * distance * t
            keys.append(M)
    elif kind == "orbit":
        # small orbit around a point `distance*4` in front of the source camera
        tgt = o + c0.forward * distance * 4
        from ..camera import look_at
        keys = []
        for a in np.linspace(-np.radians(yaw_span / 2), np.radians(yaw_span / 2), 6):
            off = (o - tgt)
            R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
            keys.append(look_at(tgt + R @ off, tgt))
    else:
        raise ValueError(kind)
    return CameraPath(keys, c0.K, c0.width, c0.height)


def render_path(world: World, out: str, kind: str = "look-around", frames: int = 72, fps: int = 24,
                yaw_span: float = 90.0, distance: float = 0.5) -> dict:
    import imageio.v2 as imageio
    path = make_path(world, kind, yaw_span, distance)
    cams = path.sample(frames)
    collisions = world.memory.check_path(cams, radius=world.memory.voxel) if world.memory is not None else []
    outp = Path(out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    cov = []
    with imageio.get_writer(outp, fps=fps, codec="libx264", quality=8, macro_block_size=8) as w:
        for c in cams:
            rgb, _, alpha = render_gaussians(world.gaussians, c, bg=(0.0, 0.0, 0.0))
            cov.append(float((alpha > 0.5).mean()))
            w.append_data((np.clip(rgb, 0, 1) * 255).astype(np.uint8))
    outp.with_suffix(".json").write_text(path.to_json(frames))
    return {"video": str(outp), "frames": frames, "path": kind, "collision_frames": collisions,
            "coverage_mean": round(float(np.mean(cov)), 4), "coverage_min": round(float(np.min(cov)), 4)}
