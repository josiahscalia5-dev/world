"""Core world-building operations shared by all pipelines.

lift_view    : RGB + geometry -> View, mesh piece, Gaussians, spatial-memory update.
expand_view  : render the world from a new camera, inpaint what is unseen, estimate and
               *align* its geometry to the existing world, then fuse only the new pixels.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from ..camera import Camera
from ..geometry.align import fit_scale_shift, harmonic_fill
from ..geometry.backproject import depth_to_mesh, depth_to_points, discontinuity_mask
from ..geometry.gaussians import GaussianCloud, gaussians_from_rgbd
from ..geometry.raster import render_mesh
from ..memory.spatial_memory import SpatialMemory
from ..world import LABEL_NONE, LABEL_SKY, MeshData, View, World


@dataclass
class Settings:
    mesh_rel_thresh: float = 0.04  # relative depth jump that cuts mesh triangles
    sky_range_factor: float = 25.0  # sky dome radius = factor * median scene depth
    min_sky_range: float = 60.0
    gauss_sigma: float = 0.6
    gauss_stride: int = 1
    drop_edge_gaussians: bool = True
    inpaint_steps: int = 6
    inpaint_dilate: int = 4
    geometry_resolution_level: int = 7
    memory_voxel: float | None = None  # default: scene-adaptive
    seam_max_rel_err: float = 0.15  # quality gate for an expansion step
    negative_prompt: str = "text, watermark, logo, people, person, blurry, lowres, distorted, frame, border"
    extra: dict = field(default_factory=dict)


def _sky_range(world: World, depth: np.ndarray, valid: np.ndarray, s: Settings) -> float:
    if "sky_range" in world.meta:
        return float(world.meta["sky_range"])
    med = float(np.median(depth[valid])) if valid.any() else 5.0
    r = max(s.min_sky_range, s.sky_range_factor * med)
    world.meta["sky_range"] = r
    return r


def lift_view(world: World, image: np.ndarray, cam: Camera, depth: np.ndarray, valid: np.ndarray,
              normals_cam: np.ndarray | None, kind: str, prompt: str, s: Settings,
              new_mask: np.ndarray | None = None, meta: dict | None = None) -> View:
    """Add a posed RGB-D view to the world. Only pixels in new_mask (default: all) create
    geometry; sky/invalid pixels become a far sky dome so exteriors have a horizon."""
    H, W = depth.shape
    vid = world.next_view_id()
    new_mask = np.ones((H, W), bool) if new_mask is None else new_mask
    sky_r = _sky_range(world, depth, valid, s)
    sky = ~valid
    # sky pixels: place on a sphere of radius sky_r around the camera
    rays = cam.pixel_rays()
    cosz = rays @ cam.forward
    d_full = np.where(valid, depth, sky_r * cosz).astype(np.float32)
    P = depth_to_points(d_full, cam)

    pieces, gpieces = [], []
    for label, region in ((LABEL_NONE, valid & new_mask), (LABEL_SKY, sky & new_mask)):
        if not region.any():
            continue
        V, F, C, pix = depth_to_mesh(d_full, image, cam, region | (new_mask & ~region & False),
                                     rel_thresh=s.mesh_rel_thresh, face_mask=region)
        if len(F):
            pieces.append(MeshData(V, F, C, np.full(len(F), vid, np.int32), np.full(len(F), label, np.int16)))
        gm = region.copy()
        if label == LABEL_NONE and s.drop_edge_gaussians:
            gm &= ~discontinuity_mask(np.where(valid, depth, np.inf), s.mesh_rel_thresh * 2.5)
        n_world = None
        if normals_cam is not None and label == LABEL_NONE:
            n_world = normals_cam.reshape(-1, 3) @ cam.c2w[:3, :3].T
            n_world = n_world.reshape(H, W, 3)
        g = gaussians_from_rgbd(P, image, gm, cam, view_id=vid, normals=n_world, stride=s.gauss_stride,
                                sigma_scale=s.gauss_sigma, label=label,
                                thickness=0.15 if label == LABEL_NONE else 0.02)
        gpieces.append(g)
    world.mesh = MeshData.concat([world.mesh] + pieces)
    world.gaussians = GaussianCloud.concat([world.gaussians] + gpieces)
    v = View(vid, cam, image, np.where(valid, depth, np.inf).astype(np.float32), valid, kind, prompt, meta or {})
    world.views.append(v)
    if world.memory is None:
        med = float(np.median(depth[valid])) if valid.any() else 5.0
        vox = s.memory_voxel or max(0.02, med / 40.0)
        world.memory = SpatialMemory(voxel=vox, far=min(sky_r, 400 * vox))
    world.memory.integrate(np.where(valid, depth, np.inf), valid, cam, image, sky=sky)
    return v


def image_to_world_view(world: World, image: np.ndarray, models, s: Settings, prompt: str = "",
                        fov_x: float | None = None, kind: str = "source") -> View:
    geo = models.get("geometry")
    r = geo(image, fov_x=fov_x, resolution_level=s.geometry_resolution_level)
    H, W = image.shape[:2]
    cam = Camera(r.K, np.eye(4), W, H) if not world.views else Camera(r.K, world.views[0].camera.c2w, W, H)
    if not r.metric:
        world.meta.setdefault("warnings", []).append("geometry backend is relative-only; scale is arbitrary")
    v = lift_view(world, image, cam, r.depth, r.valid, r.normals, kind, prompt, s)
    world.meta.setdefault("intrinsics", cam.K.tolist())
    return v


def render_world(world: World, cam: Camera):
    """Mesh render used for hole detection (exact, crisp disocclusion boundaries)."""
    m = world.mesh
    rgb, depth, mask, fid = render_mesh(m.verts, m.faces, m.colors, cam)
    sky = np.zeros_like(mask)
    if m.n_faces:
        sky[mask] = m.face_label[fid[mask]] == LABEL_SKY
    return rgb, depth, mask, sky


@dataclass
class ExpandResult:
    view: View | None
    hole_frac: float
    align: dict
    seam_rel_err: float
    accepted: bool
    seconds: float
    note: str = ""


def expand_view(world: World, cam: Camera, prompt: str, models, s: Settings, seed: int = 0,
                min_hole_frac: float = 0.01, hint: str = "") -> ExpandResult:
    t0 = time.time()
    rgb, rdepth, cover, rsky = render_world(world, cam)
    holes = ~cover
    # close single-pixel cracks between mesh pieces instead of hallucinating content there
    small = cv2.morphologyEx(holes.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
    holes = small
    hole_frac = float(holes.mean())
    if hole_frac < min_hole_frac:
        return ExpandResult(None, hole_frac, {}, 0.0, False, time.time() - t0, "nothing to reveal")
    img = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    # fill pinholes in the render for inpainting context
    pin = (~cover) & ~holes
    if pin.any():
        img = cv2.inpaint(img, pin.astype(np.uint8), 3, cv2.INPAINT_TELEA)
    k = s.inpaint_dilate
    inpaint_mask = cv2.dilate(holes.astype(np.uint8), np.ones((2 * k + 1, 2 * k + 1), np.uint8)).astype(bool)
    full_prompt = f"{prompt}, {hint}" if hint else prompt
    gen = models.get("inpaint")(img, inpaint_mask, full_prompt, negative=s.negative_prompt, seed=seed, steps=s.inpaint_steps)
    # keep every pixel we already know; only the (dilated) hole region is generated
    blend = cv2.GaussianBlur(inpaint_mask.astype(np.float32), (2 * k + 1, 2 * k + 1), 0)[..., None]
    blend = np.where(holes[..., None], 1.0, blend)
    out = (gen.astype(np.float32) * blend + img.astype(np.float32) * (1 - blend)).astype(np.uint8)

    # geometry of the completed view with the camera FOV fixed (shared intrinsics)
    r = models.get("geometry")(out, fov_x=cam.fov_x, resolution_level=s.geometry_resolution_level)
    pred = np.where(r.valid, r.depth, np.inf)
    known = cover & ~rsky & np.isfinite(rdepth)
    # align on the known pixels near the holes (most relevant for the seam), fall back to all
    ring = cv2.dilate(holes.astype(np.uint8), np.ones((61, 61), np.uint8)).astype(bool) & known
    region = ring if ring.sum() > 500 else known
    fit = fit_scale_shift(pred, rdepth, region, mode="scale", space="depth")
    if not fit["ok"]:
        return ExpandResult(None, hole_frac, fit, float("inf"), False, time.time() - t0, "alignment failed (no overlap)")
    aligned = pred * fit["scale"]
    # seam quality before correction: relative depth error on the boundary ring
    bnd = cv2.dilate(holes.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & known & np.isfinite(aligned)
    seam = float(np.median(np.abs(aligned[bnd] - rdepth[bnd]) / rdepth[bnd])) if bnd.any() else 0.0
    # harmonic correction of the log-depth residual -> continuous with existing geometry
    with np.errstate(divide="ignore", invalid="ignore"):
        res = np.where(known & np.isfinite(aligned), np.log(rdepth) - np.log(aligned), 0.0)
    corr = harmonic_fill(res, known & np.isfinite(aligned), holes & r.valid)
    new_depth = np.where(known, rdepth, aligned * np.exp(np.where(holes, corr, 0.0)))
    valid = (known | (holes & r.valid)) & np.isfinite(new_depth)
    final_img = np.where(cover[..., None], img, out)
    v = lift_view(world, final_img, cam, new_depth.astype(np.float32), valid, r.normals, "generated", full_prompt, s,
                  new_mask=holes, meta={"seed": seed, "align": fit, "seam_rel_err": seam, "hole_frac": hole_frac})
    world.log("expand", view=v.id, seed=seed, hole_frac=round(hole_frac, 4), seam_rel_err=round(seam, 4),
              align_scale=round(fit["scale"], 4), align_err=round(fit["inlier_rel_err"], 4))
    return ExpandResult(v, hole_frac, fit, seam, seam <= s.seam_max_rel_err, time.time() - t0)
