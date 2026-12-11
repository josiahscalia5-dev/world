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
from ..geometry.align import fit_scale_shift, harmonic_fill, smooth_correction_field
from ..geometry.backproject import (ORIENT_MIN, background_layer, depth_to_mesh, depth_to_points,
                                   discontinuity_mask, orientation_fractions, surface_normals)
from ..geometry.gaussians import GaussianCloud, gaussians_from_rgbd
from ..geometry.raster import render_mesh
from ..memory.spatial_memory import SpatialMemory
from ..world import LABEL_LAYER, LABEL_NONE, LABEL_SKY, MeshData, View, World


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
    seam_soft_max: float = 0.30  # last-attempt fallback limit (flagged as soft_accept in reports)
    bg_layer_px: int = 24  # hidden background continued behind occluding edges (0 = off)
    # estimated surroundings outside a single photo's frame, as a share of its long side (0 = off); labelled
    # LABEL_LAYER and counted in world.meta["estimated"] so it is never mistaken for observed geometry (Duet).
    # On 12 real TUM photos: full-frame PSNR of new views 13.36 -> 15.67 dB, unseen area covered 57% -> 88%,
    # observed pixels unchanged (-0.02 dB); +1.3 s per photo (results/real/photo_estimated_margin.json)
    estimated_margin: float = 0.25
    sky_dilate_px: int = 24  # sky dome continued behind silhouettes against the sky
    color_harmonize: bool = True  # Poisson-style colour/exposure seam correction for inpainted regions
    expand_fov_min: float = 70.0  # expansion views use at least this horizontal FOV (fewer, larger steps)
    crack_px: int = 2  # holes narrower than ~2*crack_px+1 px are filled from context, not generated
    seam_blend_px: float = 16.0  # new depth bends towards existing geometry over ~this distance from the seam
    negative_prompt: str = "text, watermark, logo, people, person, blurry, lowres, distorted, frame, border"
    # steep views: minimum share of new geometry facing the expected way (up for floor/ground,
    # down for ceiling) - calibrated on the session-3 pre-patch world, see tests/test_orientation_gate.py
    orient_gate: bool = True
    orient_min: dict = field(default_factory=lambda: dict(ORIENT_MIN))
    # source photos: snap the depth model's soft object edges to the photo's colour edges before lifting
    # (orbis/correct/depth_edges.py; measured in benchmarks/image_accuracy.py)
    depth_edge_snap: bool = False
    # mesh: keep faces on surfaces seen at a grazing angle (ground near the horizon) that the
    # depth-ratio cut would drop; 0 turns it off (orbis/geometry/backproject.py depth_to_mesh)
    mesh_plane_ratio: float = 1.5  # night street source view 97.6 -> 98.2% covered; 12 real office photos unchanged
    # source photos: pull pixels near the floor, walls and other big planes onto them (orbis/correct/depth_planes.py)
    depth_plane_flatten: bool = False
    # video frames: what to do with the soft band at depth edges before fusion (Claude Duet, real-footage A/B in
    # DUET_CHANGES §13): "off", "snap" (take the near or far side by colour) or "drop" (leave the band out;
    # neighbouring frames fill it). Default "drop" since 2026-12-11: with the SfM depth field below it gave +1.0 dB
    # held-out PSNR on two real TUM videos (docs/RECONSTRUCTION_REAL.md; Duet second account)
    video_depth_edges: str = "drop"
    # video frames: smooth per-frame depth correction anchored on the SfM points (video_to_world depth_field)
    video_depth_field: bool = True
    # video frames: give each fused splat a robust, visibility-checked mean of the colours of every captured frame
    # that sees it, instead of its one source frame's colour (orbis/correct/colour_blend.py; Claude Duet round 5)
    video_colour_blend: bool = True  # on since 2026-12-11: +0.2 to +0.6 dB on two real TUM videos
    # video frames from a relative depth model: fit disparity scale AND shift to the SfM points per frame instead of
    # one depth scale (orbis/pipelines/video.py; Duet second account)
    video_relative_affine: bool = True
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
    sky_region = sky & new_mask
    sky_img, sky_depth = image, d_full
    if s.sky_dilate_px > 0 and sky.any() and valid.any():
        # continue the far sky dome a little behind silhouettes (trees, roofs) so small camera
        # moves never look through to black; colours come only from sky pixels
        k = 2 * s.sky_dilate_px + 1
        band = cv2.dilate(sky.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool) & ~sky
        if band.any():
            sky_img = cv2.inpaint(image, (~sky).astype(np.uint8), 5, cv2.INPAINT_TELEA)
            sky_depth = (sky_r * cosz).astype(np.float32)
            sky_region = (sky | band) & new_mask
    for label, region in ((LABEL_NONE, valid & new_mask), (LABEL_SKY, sky_region)):
        if not region.any():
            continue
        dd, im = (d_full, image) if label == LABEL_NONE else (sky_depth, sky_img)
        V, F, C, pix = depth_to_mesh(dd, im, cam, region, rel_thresh=s.mesh_rel_thresh, face_mask=region,
                                     plane_ratio=getattr(s, 'mesh_plane_ratio', 0.0))
        if len(F):
            pieces.append(MeshData(V, F, C, np.full(len(F), vid, np.int32), np.full(len(F), label, np.int16)))
        gm = region.copy()
        if label == LABEL_NONE and s.drop_edge_gaussians:
            gm &= ~discontinuity_mask(np.where(valid, depth, np.inf), s.mesh_rel_thresh * 2.5)
        n_world = None
        if normals_cam is not None and label == LABEL_NONE:
            n_world = normals_cam.reshape(-1, 3) @ cam.c2w[:3, :3].T
            n_world = n_world.reshape(H, W, 3)
        Pg = P if label == LABEL_NONE else depth_to_points(sky_depth, cam)
        g = gaussians_from_rgbd(Pg, im, gm, cam, view_id=vid, normals=n_world, stride=s.gauss_stride,
                                sigma_scale=s.gauss_sigma, label=label,
                                thickness=0.15 if label == LABEL_NONE else 0.02)
        gpieces.append(g)
    if s.bg_layer_px > 0 and valid.any():
        lm, ld, lc = background_layer(np.where(valid, depth, 0.0), image, valid, s.mesh_rel_thresh, s.bg_layer_px)
        lm &= new_mask
        if lm.any():
            lc8 = lc.astype(np.uint8)
            ldf = np.where(lm, ld, 1.0).astype(np.float32)
            V, F, C, pix = depth_to_mesh(ldf, lc8, cam, lm, rel_thresh=s.mesh_rel_thresh, face_mask=lm)
            if len(F):
                pieces.append(MeshData(V, F, C, np.full(len(F), vid, np.int32), np.full(len(F), LABEL_LAYER, np.int16)))
            gpieces.append(gaussians_from_rgbd(depth_to_points(np.where(lm, ld, 1.0), cam), lc8, lm, cam, view_id=vid,
                                               stride=s.gauss_stride, sigma_scale=s.gauss_sigma, label=LABEL_LAYER))
            world.meta.setdefault("layer_pixels", 0)
            world.meta["layer_pixels"] += int(lm.sum())
    world.mesh = MeshData.concat([world.mesh] + pieces)
    world.gaussians = GaussianCloud.concat([world.gaussians] + gpieces)
    if getattr(s, "estimated_margin", 0.0) > 0 and new_mask.all() and valid.any() and not world.views:
        from ..geometry.estimated_margin import add_estimated_margin
        add_estimated_margin(world, image, cam, depth, valid, vid, s.estimated_margin, s.mesh_rel_thresh,
                             s.gauss_stride, s.gauss_sigma)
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
    depth = r.depth
    if s.depth_edge_snap:
        from ..correct.depth_edges import snap_depth_edges
        depth, info = snap_depth_edges(image, r.depth, r.valid)
        world.meta.setdefault("depth_edge_snap", []).append(info)
    if s.depth_plane_flatten:
        from ..correct.depth_planes import flatten_planes
        depth, info = flatten_planes(depth, r.valid, cam.K)
        world.meta.setdefault("depth_plane_flatten", []).append(info)
    v = lift_view(world, image, cam, depth, r.valid, r.normals, kind, prompt, s)
    world.meta.setdefault("intrinsics", cam.K.tolist())
    return v


def solid_faces(world: World) -> np.ndarray:
    """Mesh faces excluding hidden background layers (cached per mesh object). Layers are a
    fallback for small camera moves; planning and expansion treat them as *not yet known*
    so real content is generated there and then supersedes the layer."""
    m = world.mesh
    c = getattr(world, "_solid_cache", None)
    if c is not None and c[0] is m:
        return c[1]
    f = m.faces[m.face_label != LABEL_LAYER] if m.n_faces else m.faces
    world._solid_cache = (m, f)
    return f


def render_world(world: World, cam: Camera, include_layers: bool = False):
    """Mesh render used for hole detection (exact, crisp disocclusion boundaries)."""
    m = world.mesh
    faces = m.faces if include_layers else solid_faces(world)
    rgb, depth, mask, fid = render_mesh(m.verts, faces, m.colors, cam)
    sky = np.zeros_like(mask)
    if m.n_faces and len(faces):
        lab = m.face_label if include_layers else m.face_label[m.face_label != LABEL_LAYER]
        sky[mask] = lab[fid[mask]] == LABEL_SKY
    return rgb, depth, mask, sky


def drop_superseded_layers(world: World, cam: Camera, new_region: np.ndarray, new_depth: np.ndarray,
                           behind: float = 1.25) -> int:
    """Remove layer faces/Gaussians that a newly generated view now explains: they project
    into its new region and lie in front of, on, or just behind the new surface."""
    def hit(points):
        uv, z = cam.project(points)
        ok = (z > 1e-6) & np.isfinite(uv).all(1)
        u = np.zeros(len(points), np.int64)
        v = np.zeros(len(points), np.int64)
        u[ok], v[ok] = np.floor(uv[ok, 0]).astype(np.int64), np.floor(uv[ok, 1]).astype(np.int64)
        ok &= (u >= 0) & (v >= 0) & (u < cam.width) & (v < cam.height)
        res = np.zeros(len(points), bool)
        iu, iv = u[ok], v[ok]
        res[ok] = new_region[iv, iu] & (z[ok] < behind * new_depth[iv, iu])
        return res
    removed = 0
    m = world.mesh
    lf = np.nonzero(m.face_label == LABEL_LAYER)[0]
    if len(lf):
        cen = m.verts[m.faces[lf]].mean(1)
        kill = lf[hit(cen)]
        if len(kill):
            keep = np.ones(m.n_faces, bool)
            keep[kill] = False
            world.mesh = m.keep_faces(keep)
            removed += len(kill)
    g = world.gaussians
    lg = np.nonzero(g.label == LABEL_LAYER)[0]
    if len(lg):
        kill = lg[hit(g.means[lg])]
        if len(kill):
            keep = np.ones(len(g), bool)
            keep[kill] = False
            world.gaussians = g.subset(keep)
            removed += len(kill)
    return removed


def harmonize_colors(gen: np.ndarray, ref: np.ndarray, region: np.ndarray, known: np.ndarray,
                     max_offset: float = 40.0) -> tuple[np.ndarray, dict]:
    """Poisson-style seam correction for an inpainted image.

    The inpainter re-synthesises the whole frame, so its output drifts in colour/exposure
    from the rendered context we keep. We measure that drift (ref - gen) on the known ring
    around `region` and spread it smoothly into the region by solving Laplace's equation
    (harmonic fill), at half resolution since the offset is low-frequency. Returns the
    corrected image and seam colour errors before/after (mean abs, 0..255).
    """
    H, W = region.shape
    ring = cv2.dilate(region.astype(np.uint8), np.ones((11, 11), np.uint8)).astype(bool) & ~region & known
    if ring.sum() < 50:
        return gen, {}
    g, r = gen.astype(np.float32), ref.astype(np.float32)
    before = float(np.abs(g[ring] - r[ring]).mean())
    h2, w2 = max(8, H // 2), max(8, W // 2)
    reg2 = cv2.resize(region.astype(np.uint8), (w2, h2), interpolation=cv2.INTER_NEAREST).astype(bool)
    ring2 = cv2.resize(ring.astype(np.uint8), (w2, h2), interpolation=cv2.INTER_NEAREST).astype(bool) & ~reg2
    res = cv2.resize(cv2.GaussianBlur(r - g, (5, 5), 0), (w2, h2), interpolation=cv2.INTER_AREA)
    off = np.zeros((h2, w2, 3), np.float32)
    for c in range(3):
        off[..., c] = harmonic_fill(np.where(ring2, res[..., c], 0.0), ring2, reg2)
    off = cv2.resize(np.clip(off, -max_offset, max_offset), (W, H), interpolation=cv2.INTER_LINEAR)
    out = np.where(region[..., None], np.clip(g + off, 0, 255), g).astype(np.uint8)
    inner = cv2.dilate(region.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & region
    edge_in = inner & ~cv2.erode(region.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    after = float(np.abs(out[ring].astype(np.float32) - r[ring]).mean())
    return out, {"color_seam_before": round(before, 2), "color_seam_after": round(after, 2),
                 "color_offset_mean": round(float(np.abs(off[edge_in]).mean()) if edge_in.any() else 0.0, 2)}


def align_expansion_depth(pred: np.ndarray, target: np.ndarray, known: np.ndarray,
                          holes: np.ndarray, seam_max: float) -> tuple[np.ndarray, dict, float]:
    """Scale-align, then try a bounded spatial correction on difficult seams.

    The two-pixel seam band is excluded from both fits. Score the raw and corrected
    predictions there BEFORE harmonic fill or replacement with trusted depth. A missing
    validation band is a failed alignment, not a zero-error seam.
    """
    known = known & np.isfinite(target) & (target > 0)
    support = known & np.isfinite(pred) & (pred > 0)
    seam_band = cv2.dilate(holes.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & known
    check = seam_band & support
    n, eligible = int(check.sum()), int(seam_band.sum())
    info = {"seam_samples": n, "seam_eligible": eligible, "field_used": False}
    # Fewer than 16 trusted geometry pixels border the holes: they touch only sky (exterior views
    # looking up) or the image border. There is no depth seam to validate, which is not the same
    # as a failed one; the scale is still fitted on the view's real geometry below.
    vacuous = eligible < 16
    if not vacuous and (n < 16 or n < 0.25 * eligible):
        return pred, {**info, "ok": False, "failure": "insufficient seam support"}, float("inf")
    near = cv2.dilate(holes.astype(np.uint8), np.ones((61, 61), np.uint8)).astype(bool)
    train = near & support & ~seam_band
    if train.sum() <= 500:
        train = support & ~seam_band
    fit = fit_scale_shift(pred, target, train, mode="scale", space="depth")
    fit.update(info)
    if not fit["ok"] or not np.isfinite(fit["scale"]) or fit["scale"] <= 0:
        fit.update(ok=False, failure="insufficient valid fit support or invalid scale")
        return pred, fit, float("inf")
    aligned = pred * fit["scale"]
    if vacuous:
        fit.update(seam_vacuous=True)
        return aligned, fit, 0.0

    def errors(depth):
        e = np.abs(depth[check] - target[check]) / target[check]
        return float(np.median(e)), float(np.percentile(e, 90))

    raw, raw_p90 = errors(aligned)
    fit.update(seam_raw=raw, seam_raw_p90=raw_p90, seam_p90=raw_p90)
    if raw <= seam_max:
        return aligned, fit, raw

    # Reuse the robust thin-plate field from the video pipeline. Keep CPU work bounded
    # and use only already-fused depth, never newly hallucinated pixels, as anchors.
    yy, xx = np.nonzero(train)
    if len(yy) >= 20:
        idx = np.linspace(0, len(yy) - 1, min(len(yy), 4096), dtype=np.int64)
        yy, xx = yy[idx], xx[idx]
        residual = np.log(target[yy, xx]) - np.log(aligned[yy, xx])
        field, stats = smooth_correction_field(pred.shape, np.column_stack((xx, yy)), residual,
                                               cell=16, smooth=1.0, max_abs=0.5)
        fit["field"] = stats
        if stats["ok"] and np.isfinite(field).all():
            candidate = aligned * np.exp(field)
            corrected, corrected_p90 = errors(candidate)
            fit.update(seam_field=corrected, seam_field_p90=corrected_p90)
            # Do not trade a better median for worse high-error seam pixels.
            if corrected < raw and corrected_p90 <= raw_p90:
                fit.update(field_used=True, seam_p90=corrected_p90)
                return candidate, fit, corrected
    return aligned, fit, raw


@dataclass
class ExpandResult:
    view: View | None
    hole_frac: float
    align: dict
    seam_rel_err: float
    accepted: bool
    seconds: float
    note: str = ""
    skipped: bool = False
    soft_accept: bool = False


def expand_view(world: World, cam: Camera, prompt: str, models, s: Settings, seed: int = 0,
                min_hole_frac: float = 0.01, hint: str = "", allow_soft: bool = False,
                orient: tuple | None = None) -> ExpandResult:
    """Render, inpaint the holes, estimate and align depth, gate, then fuse (only if accepted).

    orient = (expected_normal, min_share) for steep views: at least min_share of the new geometry
    must face expected_normal (world up for a floor, down for a ceiling), else the candidate is
    rejected before fusion like a bad seam.
    """
    t0 = time.time()
    rgb, rdepth, cover, rsky = render_world(world, cam)
    holes_raw = ~cover
    # only regions at least ~5 px wide are *generated*; thin cracks (mesh cuts at grazing
    # angles) are filled from their surroundings instead - generating content into a comb of
    # cracks interleaves two inconsistent surfaces (zebra artefacts)
    holes = cv2.morphologyEx(holes_raw.astype(np.uint8), cv2.MORPH_OPEN,
                             np.ones((2 * s.crack_px + 1,) * 2, np.uint8)).astype(bool)
    hole_frac = float(holes.mean())
    if hole_frac < min_hole_frac:
        return ExpandResult(None, hole_frac, {}, 0.0, False, time.time() - t0, "nothing to reveal", skipped=True)
    img = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    # fill pinholes in the render for inpainting context
    pin = holes_raw & ~holes
    if pin.any():
        img = cv2.inpaint(img, pin.astype(np.uint8), 3, cv2.INPAINT_TELEA)
    k = s.inpaint_dilate
    inpaint_mask = cv2.dilate(holes.astype(np.uint8), np.ones((2 * k + 1, 2 * k + 1), np.uint8)).astype(bool)
    full_prompt = f"{prompt}, {hint}" if hint else prompt
    gen = models.get("inpaint")(img, inpaint_mask, full_prompt, negative=s.negative_prompt, seed=seed, steps=s.inpaint_steps)
    color_info = {}
    if s.color_harmonize:
        gen, color_info = harmonize_colors(gen, img, inpaint_mask, cover)
    # keep every pixel we already know; only the (dilated) hole region is generated
    blend = cv2.GaussianBlur(inpaint_mask.astype(np.float32), (2 * k + 1, 2 * k + 1), 0)[..., None]
    blend = np.where(holes[..., None], 1.0, blend)
    out = (gen.astype(np.float32) * blend + img.astype(np.float32) * (1 - blend)).astype(np.uint8)

    # The geometry model must see exactly the existing RGB on trusted pixels, not
    # blended/inpainted colours that differ from the world used as the depth anchor.
    out = np.where(cover[..., None], img, out)
    r = models.get("geometry")(out, fov_x=cam.fov_x, resolution_level=s.geometry_resolution_level)
    pred_valid = r.valid & np.isfinite(r.depth) & (r.depth > 0)
    pred = np.where(pred_valid, r.depth, np.inf)
    known = cover & ~rsky & np.isfinite(rdepth) & (rdepth > 0)
    aligned, fit, seam = align_expansion_depth(pred, rdepth, known, holes, s.seam_max_rel_err)
    fit.update(color_info)
    if not fit["ok"]:
        return ExpandResult(None, hole_frac, fit, float("inf"), False, time.time() - t0,
                            "alignment failed: " + fit["failure"])
    hard = np.isfinite(seam) and seam <= s.seam_max_rel_err
    soft = not hard and allow_soft and np.isfinite(seam) and seam <= s.seam_soft_max
    if not (hard or soft):
        # Rejected attempts never enter lift_view/drop_superseded_layers. Truncating
        # a cloud cannot restore pre-existing layers removed by a rejected attempt.
        return ExpandResult(None, hole_frac, fit, seam, False, time.time() - t0)
    # Hole depth keeps the geometry model's own shape at the fitted scale and bends towards the
    # existing geometry only near the seam: the log-depth residual is continued into the holes
    # with a screened fill that fades over s.seam_blend_px. Continuing the residual (or the
    # correction field's trend, which only the 2-px seam band validated) across the whole hole
    # made every new floor inherit the tilt of the existing floor it touched (STATUS 5d). The
    # field still decides the gate above; it no longer shapes the new surface.
    scaled = pred * fit["scale"]
    with np.errstate(divide="ignore", invalid="ignore"):
        res = np.where(known & np.isfinite(scaled), np.log(rdepth) - np.log(scaled), 0.0)
    fill = holes | pin  # generated holes + context-filled cracks both become geometry
    corr = harmonic_fill(res, known & np.isfinite(scaled), fill & pred_valid, decay_px=s.seam_blend_px)
    bend = np.abs(corr[fill & pred_valid])
    if bend.size:
        fit["hole_bend_p95"] = float(np.percentile(bend, 95))  # how far the seam blend moved new depth (log)
    new_depth = np.where(known, rdepth, scaled * np.exp(np.where(fill, corr, 0.0)))
    valid = (known | (fill & pred_valid)) & np.isfinite(new_depth)
    if orient is not None and s.orient_gate:
        o = orientation_fractions(surface_normals(new_depth, valid, cam), fill & valid, orient[0])
        fit.update(orient_frac=round(o["up"], 4), orient_min=orient[1], orient_valid=round(o["valid"], 4))
        if o["up"] < orient[1]:
            return ExpandResult(None, hole_frac, fit, seam, False, time.time() - t0,
                                f"implausible orientation: {o['up']:.2f} of new geometry faces the expected way "
                                f"(< {orient[1]:.2f})")
    # If depth shape changed, use normals derived from the corrected points.
    normals = None if fit["field_used"] else r.normals
    v = lift_view(world, out, cam, new_depth.astype(np.float32), valid, normals, "generated", full_prompt, s,
                  new_mask=fill, meta={"seed": seed, "align": fit, "seam_rel_err": seam, "hole_frac": hole_frac,
                                        "soft_accept": soft, **color_info})
    n_drop = drop_superseded_layers(world, cam, fill & valid, np.where(valid, new_depth, np.inf))
    v.meta["layers_superseded"] = n_drop
    world.log("expand", view=v.id, seed=seed, hole_frac=round(hole_frac, 4), seam_rel_err=round(seam, 4),
              align_scale=round(fit["scale"], 4), align_err=round(fit["inlier_rel_err"], 4))
    return ExpandResult(v, hole_frac, fit, seam, True, time.time() - t0, soft_accept=soft)
