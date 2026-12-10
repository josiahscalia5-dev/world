"""Lighting from an equirectangular panorama.

Conventions: the panorama is the one ``orbis.export.panorama.render_equirect`` writes. Its centre column looks
along the keyframe camera's forward axis, u grows turning right and the top row looks straight up, in the
keyframe's OpenCV frame (x right, y down, z forward). Since the world frame is the first camera, results are
converted to the exported Y-up glTF frame with (x, y, z) -> (x, -y, -z), the same flip the exporters use.

The panorama is 8-bit LDR, so every intensity here is *relative*: it is right in proportion (key light versus
ambient, colour balance, direction) but not in absolute lux. A saturated sun is clipped at 1.0, so its
relative irradiance is a lower bound.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

# real spherical-harmonic basis constants (bands 0..2) and the cosine-lobe convolution factors
_C0 = 0.282095
_C1 = 0.488603
_C2 = 1.092548
_C3 = 0.315392
_C4 = 0.546274
_A = np.array([np.pi, 2 * np.pi / 3, 2 * np.pi / 3, 2 * np.pi / 3, np.pi / 4, np.pi / 4, np.pi / 4, np.pi / 4, np.pi / 4])


def equirect_directions_cv(width: int, height: int) -> np.ndarray:
    """Unit directions (H,W,3) in the keyframe OpenCV frame; identical to export.panorama.equirect_directions."""
    lon = (np.arange(width) + 0.5) / width * 2 * np.pi - np.pi
    lat = np.pi / 2 - (np.arange(height) + 0.5) / height * np.pi
    lon, lat = np.meshgrid(lon, lat)
    return np.stack([np.cos(lat) * np.sin(lon), -np.sin(lat), np.cos(lat) * np.cos(lon)], -1)


def cv_to_gltf(v: np.ndarray) -> np.ndarray:
    return np.asarray(v, float) * np.array([1.0, -1.0, -1.0])


def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    c = np.asarray(c, np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(c, np.float64), 0, None)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def sh9_basis(d: np.ndarray) -> np.ndarray:
    """Real SH basis (..., 9) for unit directions d (..., 3)."""
    x, y, z = d[..., 0], d[..., 1], d[..., 2]
    return np.stack([np.full_like(x, _C0), _C1 * y, _C1 * z, _C1 * x, _C2 * x * y, _C2 * y * z,
                     _C3 * (3 * z * z - 1), _C2 * x * z, _C4 * (x * x - y * y)], -1)


def sh9_irradiance_at(coeffs: np.ndarray, normals: np.ndarray) -> np.ndarray:
    """Irradiance (..., 3) for unit normals from 9x3 *irradiance* coefficients (already cosine-convolved)."""
    return np.clip(sh9_basis(np.asarray(normals, float)) @ np.asarray(coeffs, float), 0, None)


def _luma(rgb: np.ndarray) -> np.ndarray:
    return rgb @ np.array([0.2126, 0.7152, 0.0722])


@dataclass
class LightingEstimate:
    frame: str = "gltf_y_up"
    coverage: float = 0.0                 # share of the sphere (by solid angle) the panorama actually shows
    sh9_irradiance: list = field(default_factory=list)  # 9 x 3 linear RGB, cosine-convolved (use sh9_irradiance_at)
    ambient_rgb: list = field(default_factory=list)     # mean linear radiance outside the key light
    key_kind: str = "diffuse"             # "sun" (small and very bright), "area" (window, lamp, sky patch) or "diffuse"
    key_direction: list = field(default_factory=list)   # unit vector pointing *towards* the light, glTF frame
    key_color: list = field(default_factory=list)       # linear RGB, max channel 1
    key_irradiance: float = 0.0           # relative irradiance the key light adds, facing it
    key_solid_angle_sr: float = 0.0
    key_concentration: float = 0.0        # 1 = a point, 0 = spread evenly around the sphere
    key_to_ambient: float = 0.0           # key irradiance over ambient irradiance (pi * ambient luma)
    gltf_intensity: float = 0.0           # key light strength written to the GLB, with ambient irradiance = 1
    clipped_share: float = 0.0            # share of key-light pixels saturated in the 8-bit panorama
    confidence: float = 0.0               # 0..1, how far to trust key_kind/key_direction (coverage x key strength)
    notes: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def estimate_lighting(pano: np.ndarray, valid: np.ndarray | None = None, top_share: float = 0.01,
                      sun_max_sr: float = 0.05, black_level: int = 0, min_key_coverage: float = 0.3,
                      min_key_to_ambient: float = 0.3) -> LightingEstimate:
    """Estimates lighting from an equirectangular panorama (H,W,3), uint8 sRGB or float linear in [0,1].

    valid: optional (H,W) mask of pixels that show the world. By default pure-black pixels (what the panorama
    renderer leaves where no splat covers the view) are treated as unknown, not as darkness.
    top_share: the brightest share of the *covered* sphere considered as key-light candidates.
    sun_max_sr: a key light smaller than this solid angle (and much brighter than the rest) is called a sun.
    black_level: for uint8 input, pixels whose channels are all <= this count as unknown (0 for the PNG the
    exporter writes; about 6 for a JPEG copy, where compression lifts pure black slightly).
    min_key_coverage / min_key_to_ambient: below these a candidate sun or area light is reported as diffuse
    (with a note), so no directional light is written for a world seen from one view.
    """
    pano = np.asarray(pano)
    if pano.ndim != 3 or pano.shape[2] < 3:
        raise ValueError("expected an (H, W, 3) panorama")
    h, w = pano.shape[:2]
    if pano.dtype == np.uint8:
        srgb = pano[..., :3].astype(np.float64) / 255.0
        lin = srgb_to_linear(srgb)
        saturated = (pano[..., :3] >= 254).any(-1)
        black = (pano[..., :3] <= black_level).all(-1)
    else:
        lin = np.clip(pano[..., :3].astype(np.float64), 0, None)
        saturated = (lin >= 0.999).any(-1)
        black = (lin == 0).all(-1)
    valid = ~black if valid is None else np.asarray(valid, bool)
    est = LightingEstimate()

    d = cv_to_gltf(equirect_directions_cv(w, h))
    lat = np.pi / 2 - (np.arange(h) + 0.5) / h * np.pi
    dw = (2 * np.pi / w) * (np.pi / h) * np.cos(lat)          # solid angle per pixel, per row
    dw = np.broadcast_to(dw[:, None], (h, w))
    wv = np.where(valid, dw, 0.0)
    cov_sr = float(wv.sum())
    est.coverage = round(cov_sr / (4 * np.pi), 4)
    if cov_sr < 0.05 * 4 * np.pi:
        raise ValueError(f"the panorama covers only {est.coverage:.1%} of the sphere; too little to estimate lighting")
    if est.coverage < 0.9:
        est.notes.append(f"panorama covers {est.coverage:.0%} of the sphere; missing directions are filled with the "
                         "mean of what is visible")

    # ---- key light: brightest share of the covered sphere, then the excess above the ambient level --------
    Y = _luma(lin)
    order = np.argsort(Y[valid])[::-1]
    yv, wvv = Y[valid][order], wv[valid][order]
    k = int(np.searchsorted(np.cumsum(wvv), top_share * cov_sr)) + 1
    thresh = yv[min(k, len(yv) - 1)]
    # solid-angle-weighted median luminance: a key light must stand clearly above it, so a uniform sky that
    # ties at the threshold never becomes the "key light"
    asc = np.argsort(Y[valid])
    cw = np.cumsum(wv[valid][asc])
    med = float(Y[valid][asc][min(int(np.searchsorted(cw, 0.5 * cw[-1])), len(asc) - 1)])
    bright = valid & (Y >= thresh) & (Y > max(1.5 * med, med + 0.02))
    rest = valid & ~bright
    amb = (lin[rest] * wv[rest, None]).sum(0) / max(wv[rest].sum(), 1e-12) if rest.any() else np.zeros(3)
    est.ambient_rgb = [round(float(v), 5) for v in amb]
    excess = np.clip(lin - amb, 0, None)
    ex_w = np.where(bright, _luma(excess) * wv, 0.0)
    vec = (d * ex_w[..., None]).sum((0, 1))
    tot = float(ex_w.sum())
    amb_irr = float(np.pi * _luma(amb))
    if tot > 1e-9:
        est.key_concentration = round(float(np.linalg.norm(vec) / tot), 4)
        kd = vec / max(np.linalg.norm(vec), 1e-12)
        col = (excess[bright] * wv[bright, None]).sum(0)
        est.key_color = [round(float(c), 5) for c in col / max(col.max(), 1e-12)]
        # irradiance a surface facing the light receives from the excess radiance (cosine-weighted)
        cosw = np.clip(d[bright] @ kd, 0, None)
        est.key_irradiance = round(float((_luma(excess[bright]) * wv[bright] * cosw).sum()), 6)
        est.key_solid_angle_sr = round(float(wv[bright].sum()), 5)
        est.key_direction = [round(float(v), 5) for v in kd]
        est.clipped_share = round(float(wv[bright & saturated].sum() / max(wv[bright].sum(), 1e-12)), 4)
        est.key_to_ambient = round(est.key_irradiance / max(amb_irr, 1e-9), 3)
        peak = float(np.percentile(Y[bright], 90))
        contrast = peak / max(float(_luma(amb)), 1e-6)
        # an 8-bit sun clips at 1.0 while a bright sky can reach 0.2, so contrast > 3 already means "much brighter"
        if est.key_concentration > 0.98 and est.key_solid_angle_sr <= sun_max_sr * 1.5 and contrast > 3:
            est.key_kind = "sun"
        elif est.key_concentration > 0.7 and est.key_to_ambient > 0.15:
            est.key_kind = "area"
        else:
            est.key_kind = "diffuse"
    # gates (COORDINATION finding 1): a single-view world shows ~6% of the sphere, and its brightest patch
    # (often a window or a lamp seen once) is not evidence of a sun. Name a key light only with enough of the
    # sphere visible and a key that clearly adds light; an 8-bit clipped sun counts, since its ratio is a
    # lower bound.
    clipped = est.clipped_share > 0.2
    if est.key_kind in ("sun", "area"):
        why = None
        if est.coverage < min_key_coverage:
            why = f"only {est.coverage:.0%} of the sphere is visible (need {min_key_coverage:.0%})"
        elif est.key_to_ambient < min_key_to_ambient and not clipped:
            why = f"key adds only {est.key_to_ambient:.2f}x the ambient light (need {min_key_to_ambient:.2f})"
        if why:
            est.notes.append(f"a possible {est.key_kind} light was not used: {why}")
            est.key_kind = "diffuse"
    cov_f = min(1.0, est.coverage / 0.6)
    if est.key_kind == "diffuse":
        est.confidence = round(cov_f, 3)
    else:
        strength = 1.0 if clipped else min(1.0, est.key_to_ambient / 1.0)
        est.confidence = round(cov_f * (0.5 + 0.5 * strength), 3)
    est.gltf_intensity = est.key_to_ambient
    if est.clipped_share > 0.2:
        est.notes.append("the key light is saturated in the 8-bit panorama; its measured strength is a lower bound")
        if est.key_kind == "sun" and est.gltf_intensity < 1.0:
            est.gltf_intensity = 1.0
            est.notes.append("heuristic: the clipped sun is written to the GLB at least as strong as the ambient light")
    if est.key_kind == "diffuse":
        est.notes.append("no clear key light: lighting is mostly even, so the ambient term carries it")

    # ---- SH9 irradiance over the whole sphere (unknown directions filled with the visible mean) ----------
    mean_rad = (lin * wv[..., None]).sum((0, 1)) / cov_sr
    filled = np.where(valid[..., None], lin, mean_rad)
    B = sh9_basis(d)
    L = np.einsum("hwk,hwc,hw->kc", B, filled, dw)
    est.sh9_irradiance = (L * _A[:, None]).round(6).tolist()
    return est


def load_panorama(path) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(path).convert("RGB"))
