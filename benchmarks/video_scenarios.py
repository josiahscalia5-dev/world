"""Ground-truth video scenarios for the video-to-world suite (VIDEO_ROADMAP V1).

Every scenario is rendered from our own procedural room (benchmarks/synthetic.py), so each frame has an
exact camera, depth map and, where relevant, masks of what must not become static geometry. They stand in
for the footage the owner targets: hand-held video, a moving character, gameplay with a HUD, cel-shaded
animation, a tripod pan, an edited video with a cut, weakly textured places, auto-exposure flicker and
blurred or paused frames. No external footage is used.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from benchmarks.synthetic import _box, camera_track, make_room, render_sequence
from orbis.camera import Camera, yaw_pitch_pose
from orbis.geometry.raster import render_mesh
from orbis.world import MeshData

SCENARIOS = ("clean", "moving_object", "hud", "cel", "rotation", "cut", "lowtex", "exposure", "blur_dup")


@dataclass
class Scenario:
    name: str
    frames: list[np.ndarray]
    cams: list[Camera]
    depths: list[np.ndarray]
    masks: dict[str, list[np.ndarray]] = field(default_factory=dict)  # "dynamic", "hud": True = not static scene
    notes: dict = field(default_factory=dict)  # what was applied (box positions, cut index, gains, ...)
    reference: list[np.ndarray] | None = None  # what the scene looks like: frames before HUD, flicker or blur


def _concat(meshes: list[MeshData]) -> MeshData:
    return MeshData.concat(meshes)


def _moving_object(n, w, h):
    room = make_room(0)
    cams = camera_track(n, w, h)
    size = np.array([0.4, 1.15, 0.4])  # a standing "character", 5 cm above the floor (y down, floor y=1.5)
    rng = np.random.default_rng(7)
    parts = _box([0, 0, 0], size, (0.85, 0.2, 0.15), rng, res=24)
    V = np.concatenate([p[0] for p in parts]).astype(np.float32)
    F = np.concatenate([p[1] + sum(len(q[0]) for q in parts[:k]) for k, p in enumerate(parts)])
    C = np.concatenate([p[2] for p in parts]).astype(np.float32)
    frames, depths, dyn, los = [], [], [], []
    for i, (c, t) in enumerate(zip(cams, np.linspace(0, 1, n))):
        lo = np.array([-1.5 + 2.5 * t, 0.3, 0.2])
        box = MeshData(V + lo.astype(np.float32), F, C, np.zeros(len(F), np.int32), np.full(len(F), -1, np.int16))
        m = _concat([room, box])
        rgb, d, mask, fid = render_mesh(m.verts, m.faces, m.colors, c)
        frames.append((np.clip(rgb, 0, 1) * 255).astype(np.uint8))
        depths.append(np.where(mask, d, np.inf))
        dyn.append(mask & (fid >= room.n_faces))
        los.append(lo.tolist())
    return Scenario("moving_object", frames, cams, depths, {"dynamic": dyn},
                    {"box_lo": los, "box_size": size.tolist()}, reference=frames)


def _hud_mask(w, h) -> tuple[np.ndarray, np.ndarray]:
    """A static game HUD: letterbox bars, health bar, minimap, crosshair and two text lines."""
    over = np.zeros((h, w, 3), np.uint8)
    mask = np.zeros((h, w), np.uint8)
    bar = int(round(0.08 * h))
    mask[:bar] = 1
    mask[h - bar:] = 1  # letterbox stays black in `over`
    y0, x0 = h - bar - max(4, h // 20) - 2, max(3, w // 40)
    cv2.rectangle(over, (x0, y0), (x0 + w // 4, y0 + max(4, h // 20)), (200, 30, 30), -1)
    cv2.rectangle(mask, (x0, y0), (x0 + w // 4, y0 + max(4, h // 20)), 1, -1)
    cv2.rectangle(over, (x0, y0), (x0 + w // 4, y0 + max(4, h // 20)), (240, 240, 240), 1)
    r = max(6, h // 9)
    cx, cy = w - r - max(3, w // 40), bar + r + 3
    cv2.circle(over, (cx, cy), r, (40, 40, 48), -1)
    cv2.circle(over, (cx, cy), r, (230, 230, 230), 1)
    cv2.circle(mask, (cx, cy), r, 1, -1)
    for dx, dy, col in ((-r // 3, r // 4, (60, 200, 60)), (r // 3, -r // 3, (220, 200, 40))):
        cv2.circle(over, (cx + dx, cy + dy), max(1, r // 6), col, -1)
    L = max(4, w // 30)
    for p0, p1 in (((w // 2 - L, h // 2), (w // 2 + L, h // 2)), ((w // 2, h // 2 - L), (w // 2, h // 2 + L))):
        cv2.line(over, p0, p1, (250, 250, 250), 1)
        cv2.line(mask, p0, p1, 1, 1)
    for row in range(2):
        y = bar + 3 + row * max(4, h // 24)
        for k in range(5 - row):
            xa = x0 + k * max(5, w // 28)
            cv2.rectangle(over, (xa, y), (xa + max(3, w // 40), y + max(2, h // 60)), (235, 235, 235), -1)
            cv2.rectangle(mask, (xa, y), (xa + max(3, w // 40), y + max(2, h // 60)), 1, -1)
    return over, mask.astype(bool)


def _outlines(frame: np.ndarray, depth: np.ndarray) -> np.ndarray:
    d = np.where(np.isfinite(depth), depth, 1e3)
    edge = np.zeros(d.shape, bool)
    for a, b in (((slice(None), slice(1, None)), (slice(None), slice(None, -1))),
                 ((slice(1, None), slice(None)), (slice(None, -1), slice(None)))):
        jump = np.abs(d[a] - d[b]) / np.minimum(d[a], d[b]) > 0.03
        edge[a] |= jump
        edge[b] |= jump
    out = frame.copy()
    out[edge] = (20, 20, 24)
    return out


def build(name: str, n: int = 24, width: int = 480, height: int = 360) -> Scenario:
    if name not in SCENARIOS:
        raise ValueError(f"unknown scenario {name!r}; choose from {SCENARIOS}")
    if name == "moving_object":
        return _moving_object(n, width, height)
    if name == "rotation":
        cams = [Camera.from_fov(70.0, width, height, yaw_pitch_pose([0, 0, 0], yaw, 0))
                for yaw in np.linspace(-50, 50, n)]
        frames, depths = render_sequence(make_room(0), cams)
        return Scenario(name, frames, cams, depths, notes={"yaw_span_deg": 100}, reference=frames)
    cams = camera_track(n, width, height)
    if name == "cut":
        k = n // 2
        a, b = make_room(0), make_room(1, size=(8.0, 3.2, 9.0))
        b.colors = b.colors[:, [2, 0, 1]].copy()  # a different place: other size, layout scale and palette
        fa, da = render_sequence(a, cams[:k])
        fb, db = render_sequence(b, cams[k:])
        return Scenario(name, fa + fb, cams, da + db, notes={"cut_index": k}, reference=fa + fb)
    texture = {"cel": "flat", "lowtex": "low"}.get(name, "noise")
    frames, depths = render_sequence(make_room(0, texture=texture), cams)
    sc = Scenario(name, list(frames), cams, depths, reference=list(frames))
    if name == "cel":  # the outlines are the look of cel animation: part of the reference
        sc.frames = [_outlines(f, d) for f, d in zip(frames, depths)]
        sc.reference = sc.frames
    elif name == "hud":
        over, mask = _hud_mask(width, height)
        sc.frames = [np.where(mask[..., None], over, f) for f in frames]
        sc.masks["hud"] = [mask.copy() for _ in frames]
    elif name == "exposure":
        gains = 1.0 + 0.25 * np.sin(2 * np.pi * np.arange(n) / 8.0)
        sc.frames = [np.clip(f.astype(np.float32) * g, 0, 255).astype(np.uint8) for f, g in zip(frames, gains)]
        sc.notes["gains"] = gains.round(4).tolist()
    elif name == "blur_dup":
        d0 = n // 2
        dups = list(range(d0 + 1, min(d0 + 5, n)))
        kernel = np.full((1, 15), 1 / 15.0, np.float32)
        blurred = [i for i in range(n) if i % 3 == 1 and i not in dups and i != d0]
        for i in blurred:
            sc.frames[i] = cv2.filter2D(sc.frames[i], -1, kernel)
        for i in dups:  # the camera pauses: same frame, pose, depth and reference view
            sc.frames[i], sc.cams[i], sc.depths[i] = sc.frames[d0].copy(), sc.cams[d0], sc.depths[d0].copy()
            sc.reference[i] = sc.reference[d0]
        sc.notes.update(blurred=blurred, duplicates=dups)
    return sc
