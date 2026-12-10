"""3D Gaussian cloud container, construction from RGB-D, and standard file formats.

The PLY layout is the de-facto 3DGS format read by SuperSplat, Spark, PlayCanvas,
gsplat/nerfstudio and most splat tools: x,y,z,nx,ny,nz,f_dc_0..2,(f_rest_*),opacity,
scale_0..2,rot_0..3, with opacity stored as a logit and scales as log values.
The writer here is our own (plyfile is GPL-3, so it is avoided).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..camera import Camera, rotmat_to_quat_wxyz

SH_C0 = 0.28209479177387814


@dataclass
class GaussianCloud:
    means: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.float32))
    scales: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.float32))  # linear std-devs
    quats: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), np.float32))  # w,x,y,z
    opacities: np.ndarray = field(default_factory=lambda: np.zeros((0,), np.float32))  # [0,1]
    colors: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.float32))  # rgb [0,1]
    view_id: np.ndarray = field(default_factory=lambda: np.zeros((0,), np.int32))
    pix: np.ndarray = field(default_factory=lambda: np.zeros((0,), np.int64))  # flat pixel idx in view
    label: np.ndarray = field(default_factory=lambda: np.zeros((0,), np.int16))  # -1 none, 1 sky

    def __len__(self):
        return int(self.means.shape[0])

    def subset(self, m) -> "GaussianCloud":
        return GaussianCloud(*(getattr(self, k)[m] for k in _FIELDS))

    @staticmethod
    def concat(items) -> "GaussianCloud":
        items = [g for g in items if g is not None and len(g)]
        if not items:
            return GaussianCloud()
        return GaussianCloud(*(np.concatenate([getattr(g, k) for g in items]) for k in _FIELDS))

    def transformed(self, T: np.ndarray, scale: float = 1.0) -> "GaussianCloud":
        """Apply a rigid transform T (4x4, rotation part orthonormal) and uniform scale."""
        g = self.subset(slice(None))
        R = T[:3, :3]
        g.means = ((self.means @ R.T) * scale + T[:3, 3]).astype(np.float32)
        from ..camera import quat_wxyz_to_rotmat
        Rq = quat_wxyz_to_rotmat(self.quats) if len(self) else np.zeros((0, 3, 3))
        g.quats = rotmat_to_quat_wxyz(R[None] @ Rq).astype(np.float32) if len(self) else self.quats
        g.scales = (self.scales * scale).astype(np.float32)
        return g

    # ---- I/O ---------------------------------------------------------------------
    def save_ply(self, path, y_up: bool = False):
        """Write standard 3DGS binary PLY. y_up=True converts to Y-up (OpenGL) axes."""
        n = len(self)
        means = self.means.astype(np.float32)
        quats = self.quats.astype(np.float32)
        if y_up:
            means = means * np.array([1, -1, -1], np.float32)
            # rotation conjugated by diag(1,-1,-1): q(w,x,y,z) -> (w,x,-y,-z)
            quats = quats * np.array([1, 1, -1, -1], np.float32)
        props = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
                 "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
        data = np.zeros((n, len(props)), np.float32)
        data[:, 0:3] = means
        data[:, 6:9] = (self.colors - 0.5) / SH_C0
        op = np.clip(self.opacities, 1e-4, 1 - 1e-4)
        data[:, 9] = np.log(op / (1 - op))
        data[:, 10:13] = np.log(np.maximum(self.scales, 1e-7))
        data[:, 13:17] = quats / np.linalg.norm(quats, axis=1, keepdims=True)
        header = "ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % n
        header += "".join("property float %s\n" % p for p in props) + "end_header\n"
        with open(path, "wb") as f:
            f.write(header.encode("ascii"))
            f.write(data.astype("<f4").tobytes())

    @staticmethod
    def load_ply(path, y_up: bool = False) -> "GaussianCloud":
        with open(path, "rb") as f:
            props, n = [], 0
            while True:
                line = f.readline().decode("ascii").strip()
                if line.startswith("element vertex"):
                    n = int(line.split()[-1])
                elif line.startswith("property"):
                    props.append(line.split()[-1])
                elif line == "end_header":
                    break
            data = np.frombuffer(f.read(n * 4 * len(props)), "<f4").reshape(n, len(props))
        col = {p: i for i, p in enumerate(props)}
        g = GaussianCloud(
            means=data[:, [col["x"], col["y"], col["z"]]].copy(),
            scales=np.exp(data[:, [col["scale_0"], col["scale_1"], col["scale_2"]]]),
            quats=data[:, [col["rot_0"], col["rot_1"], col["rot_2"], col["rot_3"]]].copy(),
            opacities=1 / (1 + np.exp(-data[:, col["opacity"]])),
            colors=np.clip(data[:, [col["f_dc_0"], col["f_dc_1"], col["f_dc_2"]]] * SH_C0 + 0.5, 0, 1),
            view_id=np.full(n, -1, np.int32), pix=np.full(n, -1, np.int64), label=np.full(n, -1, np.int16),
        )
        g.quats /= np.linalg.norm(g.quats, axis=1, keepdims=True)
        if y_up:
            g.means *= np.array([1, -1, -1], np.float32)
            g.quats *= np.array([1, 1, -1, -1], np.float32)
        return g

    def save_splat(self, path, y_up: bool = False):
        """antimatter15 '.splat' format (32 bytes/splat), sorted by importance."""
        means = self.means.astype(np.float32)
        quats = self.quats / np.linalg.norm(self.quats, axis=1, keepdims=True)
        if y_up:
            means = means * np.array([1, -1, -1], np.float32)
            quats = quats * np.array([1, 1, -1, -1])
        imp = np.prod(self.scales, axis=1) * self.opacities
        order = np.argsort(-imp)
        buf = np.zeros(len(self), dtype=[("p", "<f4", 3), ("s", "<f4", 3), ("c", "u1", 4), ("r", "u1", 4)])
        buf["p"] = means[order]
        buf["s"] = self.scales[order]
        rgba = np.concatenate([self.colors[order], self.opacities[order, None]], 1)
        buf["c"] = np.clip(rgba * 255, 0, 255).astype(np.uint8)
        buf["r"] = np.clip(quats[order] * 128 + 128, 0, 255).astype(np.uint8)
        buf.tofile(path)


_FIELDS = ["means", "scales", "quats", "opacities", "colors", "view_id", "pix", "label"]


def gaussians_from_rgbd(points: np.ndarray, rgb: np.ndarray, mask: np.ndarray, cam: Camera,
                        view_id: int = 0, normals: np.ndarray | None = None, stride: int = 1,
                        sigma_scale: float = 0.6, thickness: float = 0.15, opacity: float = 0.98,
                        label: int = -1) -> GaussianCloud:
    """Pixel-aligned, surface-aligned Gaussians from a world-space point map.

    Each Gaussian's tangent covariance comes from the local Jacobian of the point map
    (differences to neighbouring pixels), so splats tile the surface without gaps,
    including at grazing angles. The normal axis is flattened by ``thickness``.
    """
    H, W = mask.shape
    P = points[::stride, ::stride]
    C = rgb[::stride, ::stride]
    M = mask[::stride, ::stride].copy()
    h, w = M.shape
    # forward/backward differences; take the shorter one to avoid bridging discontinuities
    def diff(axis):
        f = np.zeros_like(P)
        b = np.zeros_like(P)
        if axis == 1:
            f[:, :-1] = P[:, 1:] - P[:, :-1]
            f[:, -1] = f[:, -2]
            b[:, 1:] = f[:, :-1]
            b[:, 0] = f[:, 0]
        else:
            f[:-1] = P[1:] - P[:-1]
            f[-1] = f[-2]
            b[1:] = f[:-1]
            b[0] = f[0]
        nf = np.linalg.norm(f, axis=-1)
        nbk = np.linalg.norm(b, axis=-1)
        return np.where((nf <= nbk)[..., None], f, b)
    du, dv = diff(1), diff(0)
    # footprint-based cap: at most 3x the fronto-parallel pixel footprint
    z = cam.world_to_cam(P.reshape(-1, 3))[:, 2].reshape(h, w)
    foot = np.abs(z) / cam.K[0, 0] * stride
    for d in (du, dv):
        n = np.linalg.norm(d, axis=-1, keepdims=True)
        cap = 3.0 * foot[..., None]
        d *= np.where(n > cap, cap / np.maximum(n, 1e-12), 1.0)
    if normals is not None:
        N = normals[::stride, ::stride].reshape(-1, 3)
    else:
        N = np.cross(du.reshape(-1, 3), dv.reshape(-1, 3))
    N = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    sel = M.reshape(-1)
    du, dv, N = du.reshape(-1, 3)[sel], dv.reshape(-1, 3)[sel], N[sel]
    k = sigma_scale
    cov = k * k * (du[:, :, None] * du[:, None, :] + dv[:, :, None] * dv[:, None, :])
    t = (thickness * k * 0.5 * (np.linalg.norm(du, axis=1) + np.linalg.norm(dv, axis=1))) ** 2
    cov += t[:, None, None] * (N[:, :, None] * N[:, None, :])
    cov += 1e-12 * np.eye(3)
    evals, evecs = np.linalg.eigh(cov)
    evecs[np.linalg.det(evecs) < 0, :, 0] *= -1  # proper rotation
    quats = rotmat_to_quat_wxyz(evecs)
    scales = np.sqrt(np.maximum(evals, 1e-14))
    yy, xx = np.meshgrid(np.arange(0, H, stride), np.arange(0, W, stride), indexing="ij")
    pix = (yy * W + xx).reshape(-1)[sel]
    n = int(sel.sum())
    return GaussianCloud(
        means=P.reshape(-1, 3)[sel].astype(np.float32),
        scales=scales.astype(np.float32),
        quats=quats.astype(np.float32),
        opacities=np.full(n, opacity, np.float32),
        colors=(C.reshape(-1, 3)[sel] / (255.0 if C.dtype == np.uint8 else 1.0)).astype(np.float32),
        view_id=np.full(n, view_id, np.int32),
        pix=pix.astype(np.int64),
        label=np.full(n, label, np.int16),
    )
