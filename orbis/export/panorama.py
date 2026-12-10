"""Equirectangular 360° panorama of a world, seen from the keyframe position.

Six 90° cube faces are rendered with the splat renderer and resampled to an equirectangular
image: the centre column looks along the keyframe's forward axis, u grows turning right, the top
row looks straight up. Marble exports a 2560x1280 PNG of this kind (docs/PARITY.md).
"""
from __future__ import annotations

import numpy as np

from ..camera import Camera
from ..geometry.raster import render_gaussians
from ..world import World
from .exporters import bilinear

# cube faces as rotations from the face camera to the keyframe camera (OpenCV: x right, y down, z
# forward); columns are the face camera's x, y, z axes in keyframe coordinates
FACES = {
    "front": np.eye(3),
    "right": np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], float),
    "back": np.array([[-1, 0, 0], [0, 1, 0], [0, 0, -1]], float),
    "left": np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]], float),
    "up": np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float),
    "down": np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float),
}


def _render_face(world: World, cam: Camera):
    rgb, _, alpha = render_gaussians(world.gaussians, cam)
    return rgb, alpha


def equirect_directions(width: int, height: int) -> np.ndarray:
    """Unit view directions (H,W,3) in the keyframe camera frame for every panorama pixel centre."""
    lon = (np.arange(width) + 0.5) / width * 2 * np.pi - np.pi
    lat = np.pi / 2 - (np.arange(height) + 0.5) / height * np.pi
    lon, lat = np.meshgrid(lon, lat)
    return np.stack([np.cos(lat) * np.sin(lon), -np.sin(lat), np.cos(lat) * np.cos(lon)], -1)


def render_equirect(world: World, width: int = 2560, height: int = 1280, c2w: np.ndarray | None = None,
                    face_px: int | None = None, min_alpha: float = 0.5) -> tuple[np.ndarray, float]:
    """Returns the panorama (H,W,3) uint8 and its coverage (share of pixels with alpha >= min_alpha)."""
    base = np.asarray(c2w if c2w is not None else world.views[0].camera.c2w, float)
    n = face_px or int(np.ceil(width / 4 * 1.1))  # a face spans 90° = width/4 panorama pixels; oversample 10 %
    K = np.array([[n / 2, 0, n / 2], [0, n / 2, n / 2], [0, 0, 1]], float)
    d = equirect_directions(width, height)
    # each direction belongs to the face of its dominant axis
    dom = np.argmax(np.stack([d[..., 2], d[..., 0], -d[..., 2], -d[..., 0], -d[..., 1], d[..., 1]], -1), -1)
    out = np.zeros((height, width, 3), np.float32)
    alpha = np.zeros((height, width), np.float32)
    for k, (name, R) in enumerate(FACES.items()):
        m = dom == k
        if not m.any():
            continue
        c2w_f = np.eye(4)
        c2w_f[:3, :3] = base[:3, :3] @ R
        c2w_f[:3, 3] = base[:3, 3]
        rgb, a = _render_face(world, Camera(K, c2w_f, n, n))
        df = d[m] @ R  # keyframe-frame directions in face-camera coordinates (R is orthonormal)
        x = (n / 2) * df[:, 0] / df[:, 2] + n / 2 - 0.5
        y = (n / 2) * df[:, 1] / df[:, 2] + n / 2 - 0.5
        # own sampler: cv2.remap asserts on maps with more than 32767 rows (STATUS §8)
        out[m] = bilinear(np.asarray(rgb, np.float32), x, y)
        alpha[m] = bilinear(np.asarray(a, np.float32)[..., None], x, y)[:, 0]
    img = (np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8)
    return img, round(float(np.mean(alpha >= min_alpha)), 4)
