"""Camera model, look-at helpers and smooth camera paths (OpenCV convention)."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

import numpy as np

# World "up" in our OpenCV-style world frame.
WORLD_UP = np.array([0.0, -1.0, 0.0])


@dataclass
class Camera:
    K: np.ndarray  # (3,3) intrinsics in pixels
    c2w: np.ndarray  # (4,4) camera-to-world
    width: int
    height: int

    def __post_init__(self):
        self.K = np.asarray(self.K, dtype=np.float64)
        self.c2w = np.asarray(self.c2w, dtype=np.float64)

    # ---- constructors -------------------------------------------------------------
    @staticmethod
    def from_fov(fov_x_deg: float, width: int, height: int, c2w=None) -> "Camera":
        fx = 0.5 * width / math.tan(math.radians(fov_x_deg) / 2)
        K = np.array([[fx, 0, width / 2], [0, fx, height / 2], [0, 0, 1.0]])
        return Camera(K, np.eye(4) if c2w is None else c2w, width, height)

    @staticmethod
    def from_normalized_K(Kn: np.ndarray, width: int, height: int, c2w=None) -> "Camera":
        """MoGe returns intrinsics normalised by image size."""
        K = np.array(Kn, dtype=np.float64).copy()
        K[0] *= width
        K[1] *= height
        return Camera(K, np.eye(4) if c2w is None else c2w, width, height)

    # ---- properties ---------------------------------------------------------------
    @property
    def w2c(self) -> np.ndarray:
        return np.linalg.inv(self.c2w)

    @property
    def center(self) -> np.ndarray:
        return self.c2w[:3, 3].copy()

    @property
    def forward(self) -> np.ndarray:
        return self.c2w[:3, 2].copy()

    @property
    def fov_x(self) -> float:
        return math.degrees(2 * math.atan(0.5 * self.width / self.K[0, 0]))

    @property
    def fov_y(self) -> float:
        return math.degrees(2 * math.atan(0.5 * self.height / self.K[1, 1]))

    def with_pose(self, c2w) -> "Camera":
        return Camera(self.K.copy(), np.asarray(c2w, dtype=np.float64).copy(), self.width, self.height)

    def resized(self, width: int, height: int) -> "Camera":
        K = self.K.copy()
        K[0] *= width / self.width
        K[1] *= height / self.height
        return Camera(K, self.c2w.copy(), width, height)

    # ---- geometry -----------------------------------------------------------------
    def world_to_cam(self, pts: np.ndarray) -> np.ndarray:
        w2c = self.w2c
        return pts @ w2c[:3, :3].T + w2c[:3, 3]

    def project(self, pts: np.ndarray):
        """World points (N,3) -> pixel coords (N,2) and camera depth z (N,)."""
        pc = self.world_to_cam(pts)
        z = pc[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = self.K[0, 0] * pc[:, 0] / z + self.K[0, 2]
            v = self.K[1, 1] * pc[:, 1] / z + self.K[1, 2]
        return np.stack([u, v], -1), z

    def pixel_rays(self):
        """Unit ray directions in world space for every pixel centre, shape (H,W,3)."""
        u, v = np.meshgrid(np.arange(self.width) + 0.5, np.arange(self.height) + 0.5)
        x = (u - self.K[0, 2]) / self.K[0, 0]
        y = (v - self.K[1, 2]) / self.K[1, 1]
        d = np.stack([x, y, np.ones_like(x)], -1)
        d = d @ self.c2w[:3, :3].T
        return d / np.linalg.norm(d, axis=-1, keepdims=True)

    # ---- serialisation ------------------------------------------------------------
    def to_dict(self) -> dict:
        return {"K": self.K.tolist(), "c2w": self.c2w.tolist(), "width": self.width, "height": self.height}

    @staticmethod
    def from_dict(d: dict) -> "Camera":
        return Camera(np.array(d["K"]), np.array(d["c2w"]), int(d["width"]), int(d["height"]))

    def to_opengl_dict(self) -> dict:
        """Pose in the Y-up OpenGL / glTF / three.js convention used by exporters."""
        c2w = opencv_to_opengl_world(self.c2w) @ np.diag([1, -1, -1, 1])
        return {
            "position": c2w[:3, 3].tolist(),
            "quaternion_xyzw": rotmat_to_quat_xyzw(c2w[:3, :3]).tolist(),
            "fov_y_deg": self.fov_y,
            "aspect": self.width / self.height,
            "matrix_world_column_major": c2w.T.reshape(-1).tolist(),
        }


# --- frame conversions --------------------------------------------------------------
_CV2GL = np.diag([1.0, -1.0, -1.0, 1.0])


def opencv_to_opengl_world(M: np.ndarray) -> np.ndarray:
    """Convert a 4x4 world transform from our world frame (y down, z fwd) to Y-up, -Z fwd."""
    return _CV2GL @ M


def points_opencv_to_opengl(p: np.ndarray) -> np.ndarray:
    return p * np.array([1.0, -1.0, -1.0], dtype=p.dtype)


# --- rotations ----------------------------------------------------------------------
def look_at(eye, target, up=WORLD_UP) -> np.ndarray:
    """OpenCV camera-to-world looking from eye to target (z forward, y down)."""
    eye, target, up = (np.asarray(a, dtype=np.float64) for a in (eye, target, up))
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, up)  # right = forward x up  (with up = -y this gives +x)
    if np.linalg.norm(x) < 1e-8:
        x = np.cross(z, np.array([0.0, 0.0, 1.0]))
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = x, y, z, eye
    return M


def yaw_pitch_pose(position, yaw_deg: float, pitch_deg: float = 0.0) -> np.ndarray:
    """Camera at position, rotated by yaw (positive = turn right) and pitch (positive = up)."""
    yaw, pitch = math.radians(yaw_deg), math.radians(pitch_deg)
    fwd = np.array([math.sin(yaw) * math.cos(pitch), -math.sin(pitch), math.cos(yaw) * math.cos(pitch)])
    p = np.asarray(position, dtype=np.float64)
    return look_at(p, p + fwd)


def quat_xyzw_from_rotmat(R):
    return rotmat_to_quat_xyzw(R)


def rotmat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    """Batched-safe rotation matrix -> quaternion (w,x,y,z). R: (...,3,3)."""
    R = np.asarray(R, dtype=np.float64)
    batch = R.shape[:-2]
    R = R.reshape(-1, 3, 3)
    q = np.empty((R.shape[0], 4))
    tr = R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]
    m0 = tr > 0
    s = np.sqrt(np.maximum(tr[m0] + 1.0, 1e-12)) * 2
    q[m0, 0] = 0.25 * s
    q[m0, 1] = (R[m0, 2, 1] - R[m0, 1, 2]) / s
    q[m0, 2] = (R[m0, 0, 2] - R[m0, 2, 0]) / s
    q[m0, 3] = (R[m0, 1, 0] - R[m0, 0, 1]) / s
    m1 = (~m0) & (R[:, 0, 0] > R[:, 1, 1]) & (R[:, 0, 0] > R[:, 2, 2])
    s = np.sqrt(np.maximum(1.0 + R[m1, 0, 0] - R[m1, 1, 1] - R[m1, 2, 2], 1e-12)) * 2
    q[m1, 0] = (R[m1, 2, 1] - R[m1, 1, 2]) / s
    q[m1, 1] = 0.25 * s
    q[m1, 2] = (R[m1, 0, 1] + R[m1, 1, 0]) / s
    q[m1, 3] = (R[m1, 0, 2] + R[m1, 2, 0]) / s
    m2 = (~m0) & (~m1) & (R[:, 1, 1] > R[:, 2, 2])
    s = np.sqrt(np.maximum(1.0 + R[m2, 1, 1] - R[m2, 0, 0] - R[m2, 2, 2], 1e-12)) * 2
    q[m2, 0] = (R[m2, 0, 2] - R[m2, 2, 0]) / s
    q[m2, 1] = (R[m2, 0, 1] + R[m2, 1, 0]) / s
    q[m2, 2] = 0.25 * s
    q[m2, 3] = (R[m2, 1, 2] + R[m2, 2, 1]) / s
    m3 = (~m0) & (~m1) & (~m2)
    s = np.sqrt(np.maximum(1.0 + R[m3, 2, 2] - R[m3, 0, 0] - R[m3, 1, 1], 1e-12)) * 2
    q[m3, 0] = (R[m3, 1, 0] - R[m3, 0, 1]) / s
    q[m3, 1] = (R[m3, 0, 2] + R[m3, 2, 0]) / s
    q[m3, 2] = (R[m3, 1, 2] + R[m3, 2, 1]) / s
    q[m3, 3] = 0.25 * s
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return q.reshape(*batch, 4)


def rotmat_to_quat_xyzw(R: np.ndarray) -> np.ndarray:
    q = rotmat_to_quat_wxyz(R)
    return np.concatenate([q[..., 1:], q[..., :1]], -1)


def quat_wxyz_to_rotmat(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.stack(
        [
            1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
            2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
            2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
        ],
        -1,
    )
    return R.reshape(*q.shape[:-1], 3, 3)


def slerp(q0, q1, t):
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + t * (q1 - q0)
        return q / np.linalg.norm(q)
    th = math.acos(d)
    return (math.sin((1 - t) * th) * q0 + math.sin(t * th) * q1) / math.sin(th)


# --- camera paths -------------------------------------------------------------------
@dataclass
class CameraPath:
    """Keyframed camera path: Catmull-Rom positions + slerped rotations."""

    keyframes: list = field(default_factory=list)  # list of 4x4 c2w
    K: np.ndarray | None = None
    width: int = 512
    height: int = 512

    def sample(self, n: int) -> list[Camera]:
        kf = [np.asarray(k, float) for k in self.keyframes]
        if len(kf) == 1:
            return [Camera(self.K, kf[0], self.width, self.height) for _ in range(n)]
        P = np.array([k[:3, 3] for k in kf])
        Q = rotmat_to_quat_wxyz(np.array([k[:3, :3] for k in kf]))
        for i in range(1, len(Q)):  # keep hemisphere consistent
            if np.dot(Q[i - 1], Q[i]) < 0:
                Q[i] = -Q[i]
        cams = []
        segs = len(kf) - 1
        for s in np.linspace(0, segs, n):
            i = min(int(s), segs - 1)
            t = s - i
            p0 = P[max(i - 1, 0)]
            p1, p2 = P[i], P[i + 1]
            p3 = P[min(i + 2, segs)]
            t2, t3 = t * t, t * t * t
            pos = 0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3)
            M = np.eye(4)
            M[:3, :3] = quat_wxyz_to_rotmat(slerp(Q[i], Q[i + 1], t))
            M[:3, 3] = pos
            cams.append(Camera(self.K, M, self.width, self.height))
        return cams

    # ---- generators ---------------------------------------------------------------
    @staticmethod
    def orbit(center, radius, height, n_keys=8, K=None, width=512, height_px=512, look_target=None):
        c = np.asarray(center, float)
        tgt = c if look_target is None else np.asarray(look_target, float)
        keys = []
        for a in np.linspace(0, 2 * math.pi, n_keys + 1):
            eye = c + np.array([radius * math.sin(a), -height, -radius * math.cos(a)])
            keys.append(look_at(eye, tgt))
        return CameraPath(keys, K, width, height_px)

    @staticmethod
    def look_around(position, yaw_span=360.0, pitch=0.0, n_keys=9, K=None, width=512, height_px=512):
        keys = [yaw_pitch_pose(position, y, pitch) for y in np.linspace(-yaw_span / 2, yaw_span / 2, n_keys)]
        return CameraPath(keys, K, width, height_px)

    @staticmethod
    def dolly(start, end, yaw_deg=0.0, n_keys=2, K=None, width=512, height_px=512):
        keys = [yaw_pitch_pose(np.asarray(start) + t * (np.asarray(end) - np.asarray(start)), yaw_deg) for t in np.linspace(0, 1, n_keys)]
        return CameraPath(keys, K, width, height_px)

    def to_json(self, n_samples: int = 120) -> str:
        cams = self.sample(n_samples)
        return json.dumps(
            {
                "convention": "OpenGL / glTF (Y-up, -Z forward), metres",
                "frames": [c.to_opengl_dict() for c in cams],
                "opencv_frames": [c.to_dict() for c in cams],
            }
        )
