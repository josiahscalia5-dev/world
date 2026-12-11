"""Video / multi-image -> world.

frames -> pycolmap SfM (poses, intrinsics, sparse points; BSD-3) -> MoGe depth per frame with
the SfM focal length -> metric scale + per-frame alignment to the sparse points ->
multi-view consistency filtering -> TSDF fusion (mesh) + Gaussians -> spatial memory.
Every `holdout_every`-th frame is excluded from fusion and used for novel-view evaluation.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ..camera import Camera
from ..geometry.align import fit_scale_shift, smooth_correction_field
from ..geometry.backproject import depth_to_points, discontinuity_mask
from ..geometry.gaussians import GaussianCloud, gaussians_from_rgbd
from ..geometry.mesh_ops import repair_mesh
from ..geometry.tsdf import TSDFVolume
from ..memory.spatial_memory import SpatialMemory
from ..world import LABEL_NONE, View, World
from .video_prep import VideoPrep, apply_gains, exposure_gains, prepare_frames


def load_frames(src: str, max_frames: int = 24, max_side: int = 640, candidates: int | None = None) -> list[np.ndarray]:
    """Frames sampled evenly from a video file or a folder of images; with `candidates`, max_frames x candidates
    of them, for keyframe selection to choose from."""
    p = Path(src)
    max_frames = max_frames * (candidates or 1)
    imgs = []
    if p.is_dir():
        files = sorted([f for f in p.iterdir() if f.suffix.lower() in (".png", ".jpg", ".jpeg")])
        idx = np.linspace(0, len(files) - 1, min(max_frames, len(files))).round().astype(int)
        imgs = [np.asarray(Image.open(files[i]).convert("RGB")) for i in idx]
    else:
        cap = cv2.VideoCapture(str(p))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        idx = set(np.linspace(0, max(n - 1, 0), min(max_frames, max(n, 1))).round().astype(int).tolist())
        i = 0
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            if i in idx:
                imgs.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
            i += 1
        cap.release()
    out = []
    for im in imgs:
        H, W = im.shape[:2]
        s = min(1.0, max_side / max(H, W))
        if s < 1:
            im = np.asarray(Image.fromarray(im).resize((int(W * s) // 2 * 2, int(H * s) // 2 * 2), Image.LANCZOS))
        out.append(im)
    return out


SFM_MIN_POINTS = 50


def pick_sfm_model(recs: dict):
    """The COLMAP model with the most registered frames among those with >= 2 frames and >= 50 3D points.

    COLMAP can return a model that registered frames but kept no 3D points (pure camera rotation: nothing can be
    triangulated); such a model cannot place geometry, so it fails here with a clear message."""
    ok = [r for r in recs.values() if r.num_reg_images() >= 2 and r.num_points3D() >= SFM_MIN_POINTS]
    if not ok:
        best = max(recs.values(), key=lambda r: r.num_reg_images())
        raise RuntimeError(f"SfM failed: the largest model registered {best.num_reg_images()} frames but kept only "
                           f"{best.num_points3D()} 3D points (pure camera rotation, or too little texture/parallax?)")
    return max(ok, key=lambda r: (r.num_reg_images(), r.num_points3D()))


FOV_PLAUSIBLE = (15.0, 125.0)  # horizontal field of view, degrees: video cameras and game cameras fall inside


def run_sfm(frames: list[np.ndarray], work: Path, log=print, mask: np.ndarray | None = None,
            focal: float | None = None):
    """COLMAP SfM on the frames. `mask` (H, W; True = overlay) keeps features out of static overlays. `focal`
    (pixels), when given, is used as a fixed focal length instead of being estimated (Duet: lens cross-check)."""
    import pycolmap
    img_dir = work / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    for i, f in enumerate(frames):
        Image.fromarray(f).save(img_dir / f"{i:04d}.png")
    db = work / "db.db"
    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = "PINHOLE"
    H0, W0 = frames[0].shape[:2]
    if focal is not None:
        reader.camera_params = f"{focal},{focal},{W0 / 2},{H0 / 2}"
    if mask is not None:  # COLMAP's convention: masks/<image file name>.png, black = no features
        mdir = work / "masks"
        mdir.mkdir(parents=True, exist_ok=True)
        m = Image.fromarray(np.where(mask, 0, 255).astype(np.uint8))
        for i in range(len(frames)):
            m.save(mdir / f"{i:04d}.png.png")
        reader.mask_path = str(mdir)
    pycolmap.extract_features(db, img_dir, camera_mode=pycolmap.CameraMode.SINGLE, reader_options=reader,
                              device=pycolmap.Device.cpu)
    if len(frames) <= 40:
        pycolmap.match_exhaustive(db, device=pycolmap.Device.cpu)
    else:
        pycolmap.match_sequential(db, device=pycolmap.Device.cpu)
    (work / "sparse").mkdir(exist_ok=True)
    opts = pycolmap.IncrementalPipelineOptions()
    if focal is not None:
        opts.ba_refine_focal_length = False
        opts.ba_refine_principal_point = False
    recs = pycolmap.incremental_mapping(db, img_dir, work / "sparse", options=opts)
    if not recs:
        raise RuntimeError("SfM failed: no reconstruction (too little texture/parallax?)")
    rec = pick_sfm_model(recs)
    log(f"[sfm] registered {rec.num_reg_images()}/{len(frames)} frames, {rec.num_points3D()} points")
    poses, K, sparse = {}, None, {}
    for iid, im in rec.images.items():
        if not im.has_pose:
            continue
        fi = int(Path(im.name).stem)
        M = np.eye(4)
        M[:3, :4] = im.cam_from_world().matrix()
        poses[fi] = np.linalg.inv(M)
        K = rec.cameras[im.camera_id].calibration_matrix()
        uv, xyz, pid = [], [], []
        for p2 in im.points2D:
            if p2.has_point3D():
                uv.append(p2.xy)
                xyz.append(rec.points3D[p2.point3D_id].xyz)
                pid.append(p2.point3D_id)
        sparse[fi] = (np.array(uv).reshape(-1, 2), np.array(xyz).reshape(-1, 3), np.array(pid, np.int64))
    fov = float(np.degrees(2 * np.arctan(0.5 * W0 / K[0, 0]))) if K is not None else float("nan")
    if not FOV_PLAUSIBLE[0] <= fov <= FOV_PLAUSIBLE[1]:  # Duet: a 166-degree "lens" on a cartoon clip broke the world
        raise RuntimeError(f"SfM failed: its focal length means a {fov:.0f} degree field of view, "
                           f"outside the plausible {FOV_PLAUSIBLE[0]}-{FOV_PLAUSIBLE[1]} degrees")
    pts = np.array([p.xyz for p in rec.points3D.values()])
    cols = np.array([p.color for p in rec.points3D.values()]) / 255.0
    return poses, np.asarray(K, np.float64), sparse, pts, cols


def correct_depth_with_sparse(depth: np.ndarray, valid: np.ndarray, uv: np.ndarray, z: np.ndarray,
                              **field_kw) -> tuple[np.ndarray, dict]:
    """SfM-anchored smooth correction of an (already scaled) monocular depth map.

    ``uv`` are COLMAP pixel coordinates (pixel centres at +0.5), ``z`` the metric depth of the
    same sparse points in this camera. Fits a smooth log-ratio field (geometry.align.
    smooth_correction_field) and returns (depth * exp(field), info)."""
    H, W = depth.shape
    if len(uv) == 0:
        return depth, {"ok": False, "n": 0}
    iu = np.clip(uv[:, 0].astype(int), 0, W - 1)
    iv = np.clip(uv[:, 1].astype(int), 0, H - 1)
    d = depth[iv, iu]
    ok = valid[iv, iu] & np.isfinite(d) & (d > 0) & np.isfinite(z) & (z > 0)
    field, info = smooth_correction_field((H, W), uv[ok] - 0.5, np.log(z[ok] / d[ok]), **field_kw)
    if not info["ok"]:
        return depth, info
    return np.where(valid, depth * np.exp(field), depth).astype(np.float32), info


def _tracking_fallback(frames, overlay, err, geo, s, st, log) -> dict:
    """SfM placed nothing usable. First try the clip as a camera turning in place (homographies, no depth
    needed); otherwise track it with optical flow + depth PnP (flat-shaded, weak-texture and short clips). Returns
    {"kind", "poses", "K", "sparse", "pts", "cols", "preds", "info"}; raises the SfM error, with both reasons
    added, when neither works."""
    from .flow_track import track_with_depth
    from .rotation_track import track_rotations
    n = len(frames)
    H, W = frames[0].shape[:2]
    empty = {i: (np.zeros((0, 2)), np.zeros((0, 3)), np.zeros(0, np.int64)) for i in range(n)}
    log(f"[sfm] {err}; trying fallback tracking")
    why = []
    with st("sfm:rotation"):
        try:
            rot = track_rotations(frames, mask=overlay, log=log)
            if rot["plausible"]:
                return {"kind": "rotation", "poses": rot["poses"], "K": rot["K"], "sparse": empty,
                        "pts": np.zeros((0, 3)), "cols": np.zeros((0, 3)), "preds": {},
                        "info": {k: rot[k] for k in ("median_inlier_ratio", "parallax_per_mille", "focal_residual")}}
            why.append(f"the frames do not fit a camera turning in place (median inlier ratio "
                       f"{rot['median_inlier_ratio']}, parallax {rot['parallax_per_mille']}, focal residual "
                       f"{rot['focal_residual']})")
        except RuntimeError as e2:
            why.append(f"rotation-only tracking also failed: {e2}")
    with st("sfm:flow"):
        # intrinsics from the depth model on the first frame, then every frame's depth at that field of view
        r0 = geo(frames[0], fov_x=None, resolution_level=s.geometry_resolution_level)
        K0 = getattr(r0, "K", None)
        if K0 is None or not np.all(np.isfinite(K0)):
            K0 = Camera.from_fov(60.0, W, H, np.eye(4)).K
        K = np.array([[K0[0, 0], 0, W / 2], [0, K0[0, 0], H / 2], [0, 0, 1.0]])  # square pixels, centred
        fov_x = float(np.degrees(2 * np.arctan(0.5 * W / K[0, 0])))
        preds = {}

        def depth(i):
            if i not in preds:
                preds[i] = geo(frames[i], fov_x=fov_x, resolution_level=s.geometry_resolution_level)
            return preds[i].depth, preds[i].valid

        try:
            ft = track_with_depth(frames, depth, K, mask=overlay, log=log)
        except RuntimeError as e3:
            why.append(str(e3))
            raise RuntimeError(f"{err} ({'; '.join(why)})") from err
    return {"kind": "flow", "poses": ft["poses"], "K": K, "sparse": ft["sparse"], "pts": ft["pts"],
            "cols": ft["cols"], "preds": preds, "info": {"runs": ft["runs"], "registered": len(ft["registered"])}}


def _align_rotation_depths(preds, ids, poses, K, W, H, log, step: int = 4) -> None:
    """Rotation-only clips have no SfM points to fix each frame's depth scale, so chain the scales instead: with
    no camera translation, pixel p of frame i is the same ray as pixel K R_ji K^-1 p of frame j, so where both
    frames see a point their depths must agree (up to the ray's z component). Scales frame depths in place."""
    Ki = np.linalg.inv(K)
    vv, uu = np.mgrid[step // 2:H:step, step // 2:W:step]
    rays = np.stack([uu.ravel() + 0.5, vv.ravel() + 0.5, np.ones(uu.size)], 1) @ Ki.T
    gains = {ids[0]: 1.0}
    for a, b in zip(ids[:-1], ids[1:]):
        R_ba = poses[b][:3, :3].T @ poses[a][:3, :3]
        d_a = preds[a].depth[vv, uu].ravel()
        ok_a = preds[a].valid[vv, uu].ravel() & np.isfinite(d_a)
        q = rays @ R_ba.T  # direction in camera b of each frame-a ray (scaled so frame-a z = 1)
        zq = q[:, 2]
        u = (q[:, 0] / np.where(zq > 0, zq, 1) * K[0, 0] + K[0, 2])
        v = (q[:, 1] / np.where(zq > 0, zq, 1) * K[1, 1] + K[1, 2])
        inb = ok_a & (zq > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        r = np.nan
        if inb.sum() > 50:
            ub, vb = u[inb].astype(int), v[inb].astype(int)
            d_b = preds[b].depth[vb, ub]
            ok = preds[b].valid[vb, ub] & np.isfinite(d_b) & (d_b > 0)
            if ok.sum() > 50:
                r = float(np.median((d_a[inb][ok] * zq[inb][ok]) * gains[a] / d_b[ok]))
        gains[b] = r if np.isfinite(r) and 0.2 < r < 5 else gains[a]
    for i in ids:
        if gains[i] != 1.0:
            preds[i].depth = preds[i].depth * gains[i]
    g = np.array([gains[i] for i in ids])
    log(f"[rotation] chained depth scales across {len(ids)} frames: {g.min():.3f}-{g.max():.3f}")


def video_to_world(src: str, models, s, max_frames: int = 24, holdout_every: int = 6, tsdf_dim: int = 192,
                   log=print, stage=None, frames: list[np.ndarray] | None = None,
                   depth_field: bool = False, prep: VideoPrep | None = None, fallback_tracking: bool = True) -> World:
    """With `prep` (video_prep.VideoPrep), frames are prepared first: keyframes (blur, pauses, cuts), static
    overlays masked out of SfM and of every fused pixel, and per-frame exposure divided out after SfM. Blurred
    frames kept only to fill the frame budget (prep report "geometry_only") add depth but no splat colour or
    texture, and are never held out. View ids stay the input frame numbers.

    With `fallback_tracking` (default), a clip that SfM cannot reconstruct is tracked another way: as a camera
    turning in place (pipelines/rotation_track.py) when the frames fit that, otherwise with optical flow + depth
    PnP (pipelines/flow_track.py), keeping the longest unbroken run of frames. If both fail, the SfM error is
    raised with their reasons. `world.meta["tracking"]` says which tracker placed the cameras."""
    from .generate import _null
    st = stage or (lambda name: _null())
    if frames is None:
        frames = load_frames(src, max_frames, candidates=prep.candidates_per_frame if prep and prep.keyframes else None)
    fid = list(range(len(frames)))  # input frame number of each frame we reconstruct
    overlay, prep_info = None, None
    if prep is not None:
        with st("video:prep"):
            frames, fid, overlay, prep_info = prepare_frames(frames, prep, max_frames, log)
    H, W = frames[0].shape[:2]
    geo = models.get("geometry")
    if prep is not None and prep.overlay_depth and overlay is not None:
        from ..correct.overlay_depth import OverlayFreeGeometry, overlay_free
        geo = overlay_free(geo, overlay)
        if prep_info is not None and isinstance(geo, OverlayFreeGeometry):
            prep_info["overlay_depth"] = {"cropped_px": [int(v) for v in geo.box],
                                          "inpainted_share": round(float(geo.inner.mean()), 4)}
    work = Path(tempfile.mkdtemp(prefix="orbis_sfm_"))
    fb = None
    try:
        with st("sfm"):
            poses, K, sparse, pts, cols = run_sfm(frames, work, log, mask=overlay)
    except RuntimeError as e:
        if not fallback_tracking or not str(e).startswith("SfM failed"):
            raise
        fb = _tracking_fallback(frames, overlay, e, geo, s, st, log)
        poses, K, sparse, pts, cols = fb["poses"], fb["K"], fb["sparse"], fb["pts"], fb["cols"]
    finally:
        shutil.rmtree(work, ignore_errors=True)
    lens_preds = {}
    if prep is not None and fb is None and (prep.lens_check if prep.lens_check is not None
                                            else overlay is not None and overlay.mean() > 0.05):
        from ..correct.lens_check import check_lens

        def sfm_at(f):
            wk = Path(tempfile.mkdtemp(prefix="orbis_sfm_lens_"))
            try:
                return run_sfm(frames, wk, lambda *a: None, mask=overlay, focal=f)
            finally:
                shutil.rmtree(wk, ignore_errors=True)
        with st("sfm:lens"):
            (poses, K, sparse, pts, cols), lens_preds, lens_rep = check_lens(
                frames, (poses, K, sparse, pts, cols), sfm_at, geo, s.geometry_resolution_level, log=log)
        if prep_info is not None:
            prep_info["lens_check"] = lens_rep
    # tracking quality report + outlier filter (Claude Duet, Precision AI): bad matches would otherwise pull the
    # depth correction and the exposure gains off
    from ..inspect.sfm import filter_sparse_outliers, sfm_findings
    sfm_q = sfm_findings(poses, K, sparse, len(frames), (W, H))
    sparse, filt = filter_sparse_outliers(poses, K, sparse)
    sfm_q["outliers_removed"] = filt["removed"]
    if fb is not None:  # fallback tracks are not triangulated from many views: those findings say nothing here
        sfm_q["issues"] = [i for i in sfm_q["issues"] if i["kind"] not in ("low_parallax", "clustered_features", "inaccurate_tracking")]
        if fb["kind"] == "rotation":
            sfm_q["issues"].append({"kind": "rotation_only", "severity": "info",
                                    "detail": "the camera turned in place, so SfM had nothing to triangulate; cameras come "
                                              "from frame-to-frame homographies and the depth model alone sets the geometry",
                                    "fix": "walk a few steps while filming to get true 3D tracking"})
        else:
            sfm_q["issues"].append({"kind": "fallback_tracking", "severity": "warning",
                                    "detail": "SfM could not track this clip (flat shading, weak texture or too few frames); "
                                              "cameras come from optical flow and the depth model, which can drift over "
                                              "long clips",
                                    "fix": "use a sharper, more textured clip, or film more slowly"})
        sfm_q["fallback_tracker"] = {"kind": fb["kind"], **fb["info"]}
    log(f"[sfm] reprojection median {sfm_q['reproj_px_median']} px, ray angle median {sfm_q['tri_angle_deg_median']} deg, "
        f"{filt['removed']} outlier points dropped" + "".join(f"; {i['kind']}" for i in sfm_q["issues"]))
    ids = sorted(poses)
    if prep is not None and prep.exposure:
        gains = exposure_gains(frames, sparse)
        frames = apply_gains(frames, gains)
        if np.abs(gains - 1).max() > 0.02:
            lens_preds = {}  # made before the gains were divided out
        prep_info["exposure_gain_range"] = [round(float(gains.min()), 4), round(float(gains.max()), 4)]
        log(f"[prep] exposure gains {gains.min():.3f}-{gains.max():.3f} divided out")
    scene = np.ones((H, W), bool) if overlay is None else ~overlay
    geo_only = set(prep_info.get("geometry_only", [])) if prep_info else set()
    colour = {i: fid[i] not in geo_only for i in range(len(frames))}  # blurred fill frames give depth only
    # world frame := first registered camera (OpenCV), as everywhere else in orbis
    T0 = np.linalg.inv(poses[ids[0]])
    poses = {i: T0 @ poses[i] for i in ids}
    sparse = {i: (uv, xyz @ T0[:3, :3].T + T0[:3, 3], pid) for i, (uv, xyz, pid) in sparse.items()}
    fov_x = float(np.degrees(2 * np.arctan(0.5 * W / K[0, 0])))
    depth_field = depth_field or bool(getattr(s, "video_depth_field", False))
    preds, ratios = {}, []
    with st("geometry:frames"):
        for i in ids:
            r = fb["preds"].get(i) if fb is not None else lens_preds.get(i)
            if r is None:
                r = geo(frames[i], fov_x=fov_x, resolution_level=s.geometry_resolution_level)
            preds[i] = r
            cam = Camera(K, poses[i], W, H)
            uv, xyz, _ = sparse[i]
            if len(uv) < 10:
                continue
            _, z = cam.project(xyz)
            u = np.clip(uv[:, 0].astype(int), 0, W - 1)
            v = np.clip(uv[:, 1].astype(int), 0, H - 1)
            d = r.depth[v, u]
            ok = np.isfinite(d) & (z > 0) & r.valid[v, u]
            ratios.append(np.median(d[ok] / z[ok]) if ok.sum() > 10 else np.nan)
    metric = float(np.nanmedian(ratios)) if ratios else 1.0
    log(f"[scale] metric scale factor (MoGe / SfM) = {metric:.4f}")
    for i in ids:
        poses[i] = poses[i].copy()
        poses[i][:3, 3] *= metric
        uv, xyz, pid = sparse[i]
        sparse[i] = (uv, xyz * metric, pid)
    pts = pts @ T0[:3, :3].T + T0[:3, 3]
    pts *= metric

    if fb is not None and fb["kind"] == "rotation":
        _align_rotation_depths(preds, ids, poses, K, W, H, log)
    world = World({"mode": "video-to-world", "source": str(src), "frames": len(frames), "registered": len(ids),
                   "metric_scale": metric, "fov_x": fov_x, "scene_type": "captured",
                   "sfm_quality": {k: v for k, v in sfm_q.items() if k != "reproj_px_per_frame"},
                   "rotation_only": fb is not None and fb["kind"] == "rotation",
                   "tracking": "sfm" if fb is None else fb["kind"]})
    aligned, edge_stats = {}, []
    for i in ids:
        cam = Camera(K, poses[i], W, H)
        r = preds[i]
        uv, xyz, _ = sparse[i]
        sp = np.full((H, W), np.nan)
        if len(uv):
            _, z = cam.project(xyz)
            u = np.clip(uv[:, 0].astype(int), 0, W - 1)
            v = np.clip(uv[:, 1].astype(int), 0, H - 1)
            sp[v, u] = z
        fit = fit_scale_shift(r.depth, sp, np.isfinite(sp) & r.valid, mode="scale")
        d = np.where(r.valid, r.depth * (fit["scale"] if fit["ok"] else 1.0), np.inf).astype(np.float32)
        if not getattr(r, "metric", True) and getattr(s, "video_relative_affine", True):
            # relative models (Depth Anything) are defined only up to scale AND shift of disparity, so one depth
            # scale per frame leaves a different warp in every frame and the fused world smears. Fit both to the
            # SfM points in disparity (Duet second account; measured in docs/RECONSTRUCTION_REAL.md).
            fa = fit_scale_shift(r.depth, sp, np.isfinite(sp) & r.valid, mode="affine", space="disparity")
            if fa["ok"] and fa["n"] >= 30 and fa["scale"] > 0:
                from ..geometry.align import apply_scale_shift
                da = apply_scale_shift(r.depth, fa).astype(np.float32)
                near = float(np.nanpercentile(sp[np.isfinite(sp)], 2)) if np.isfinite(sp).any() else 0.0
                # keep the fit only where it stays sane (positive, not past 20x the SfM range)
                ok_px = np.isfinite(da) & (da > 0.3 * near) & (da < 20 * float(np.nanmax(sp)))
                d = np.where(r.valid & ok_px, da, np.inf).astype(np.float32)
                fit = fa
        edge_mode = getattr(s, "video_depth_edges", "off")
        if edge_mode == "snap":
            from ..correct.depth_edges import snap_depth_edges
            d, einfo = snap_depth_edges(frames[i], d, r.valid & np.isfinite(d))
            d = np.where(r.valid, d, np.inf).astype(np.float32)
            edge_stats.append(einfo)
        elif edge_mode == "drop":
            from ..correct.depth_edges import edge_band
            band = edge_band(d, r.valid & np.isfinite(d))
            d = np.where(band, np.inf, d).astype(np.float32)
            edge_stats.append({"dropped_share": round(float(band.mean()), 4)})
        if depth_field and len(uv):
            d, finfo = correct_depth_with_sparse(d, r.valid & np.isfinite(d), uv, z)
            fit = {**fit, "field": finfo}
        aligned[i] = (d, r.valid & np.isfinite(d) & scene, fit)
    if depth_field:
        fi = [aligned[i][2]["field"] for i in ids if aligned[i][2].get("field", {}).get("ok")]
        if fi:
            log(f"[depth-field] {len(fi)}/{len(ids)} frames corrected; median |log ratio| at SfM points "
                f"{np.median([f['med_abs_before'] for f in fi]):.4f} -> {np.median([f['med_abs_after'] for f in fi]):.4f}")
        world_field = {"frames_corrected": len(fi), "med_abs_before": float(np.median([f["med_abs_before"] for f in fi])) if fi else None,
                       "med_abs_after": float(np.median([f["med_abs_after"] for f in fi])) if fi else None}
    else:
        world_field = {"frames_corrected": 0}
    world.meta["depth_field"] = world_field
    if edge_stats:
        world.meta["video_depth_edges"] = {"mode": getattr(s, "video_depth_edges", "off"), "frames": edge_stats}
    if prep_info is not None:
        world.meta["video_prep"] = prep_info
    # multi-view consistency filter (neighbouring frames must agree within 5%)
    sharp_ids = [i for i in ids if colour[i]]
    holdout = set(sharp_ids[holdout_every // 2::holdout_every]) if holdout_every else set()
    fuse_ids = [i for i in ids if i not in holdout]
    consistent = {}
    for k, i in enumerate(fuse_ids):
        d, valid, _ = aligned[i]
        cam = Camera(K, poses[i], W, H)
        P = depth_to_points(np.where(valid, d, 1.0), cam)
        votes = np.zeros((H, W), np.int32)
        seen = np.zeros((H, W), np.int32)
        for j in fuse_ids[max(0, k - 2):k + 3]:
            if j == i:
                continue
            dj, vj, _ = aligned[j]
            cj = Camera(K, poses[j], W, H)
            uvj, zj = cj.project(P.reshape(-1, 3))
            uu, vv = np.round(uvj[:, 0] - 0.5).astype(int), np.round(uvj[:, 1] - 0.5).astype(int)
            inside = (uu >= 0) & (vv >= 0) & (uu < W) & (vv < H) & (zj > 0)
            ref = np.full(len(zj), np.nan)
            ref[inside] = np.where(vj[vv[inside], uu[inside]], dj[vv[inside], uu[inside]], np.nan)
            ok = np.isfinite(ref)
            agree = ok & (np.abs(zj - ref) / np.where(ok, ref, 1) < 0.05)
            seen += ok.reshape(H, W)
            votes += agree.reshape(H, W)
        # keep pixels confirmed by >=1 neighbour, or never seen by a neighbour (frame edges)
        consistent[i] = valid & ((votes >= 1) | (seen == 0)) & ~discontinuity_mask(np.where(valid, d, np.inf), 0.08)
    with st("fusion:tsdf"):
        allp = np.concatenate([depth_to_points(np.where(consistent[i], aligned[i][0], 1.0), Camera(K, poses[i], W, H))[consistent[i]][::50]
                               for i in fuse_ids])
        vol = TSDFVolume.auto(allp, max_dim=tsdf_dim)
        for i in fuse_ids:
            vol.integrate(np.where(consistent[i], aligned[i][0], np.inf), frames[i], Camera(K, poses[i], W, H))
        mesh = vol.extract_mesh(min_weight=2.0)
        mesh, rep = repair_mesh(mesh, min_component_faces=200, max_edge_rel=None)
        world.meta["tsdf"] = {"voxel": vol.voxel, "dims": list(vol.tsdf.shape), "repair": rep}
    # assign each face to the closest frame that sees it (for texture baking)
    cen = mesh.verts[mesh.faces].mean(1) if mesh.n_faces else np.zeros((0, 3))
    tex_ids = [i for i in fuse_ids if colour[i]] or fuse_ids
    best = np.full(len(cen), tex_ids[0], np.int32)
    bestd = np.full(len(cen), np.inf)
    for i in tex_ids:
        cam = Camera(K, poses[i], W, H)
        uv, z = cam.project(cen)
        ins = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 1] >= 0) & (uv[:, 0] < W) & (uv[:, 1] < H)
        upd = ins & (z < bestd)
        best[upd], bestd[upd] = i, z[upd]
    mesh.face_view = np.asarray(fid, np.int32)[best]
    world.mesh = mesh
    with st("fusion:gaussians"):
        gs = []
        foot = []
        for i in [i for i in fuse_ids if colour[i]] or fuse_ids:
            cam = Camera(K, poses[i], W, H)
            d = aligned[i][0]
            P = depth_to_points(np.where(consistent[i], d, 1.0), cam)
            gs.append(gaussians_from_rgbd(P, frames[i], consistent[i], cam, view_id=fid[i], stride=2, sigma_scale=s.gauss_sigma, label=LABEL_NONE))
            foot.append(np.median(d[consistent[i]]) / K[0, 0] * 2 if consistent[i].any() else 0.01)
        g = GaussianCloud.concat(gs)
        vox = float(np.median(foot)) * 1.5
        key = np.floor(g.means / vox).astype(np.int64)
        _, keep = np.unique(key, axis=0, return_index=True)
        world.gaussians = g.subset(np.sort(keep))
        log(f"[fusion] {len(g)} -> {len(world.gaussians)} gaussians after voxel dedup ({vox*100:.1f} cm)")
    if getattr(s, "video_colour_blend", False) and len(world.gaussians):
        with st("fusion:colour_blend"):
            from ..correct.colour_blend import BlendFrame, blend_colours, frame_sharpness
            cids = [i for i in fuse_ids if colour[i]] or fuse_ids
            sharp = np.array([frame_sharpness(frames[i]) for i in cids])
            rel = sharp / max(float(np.median(sharp)), 1e-12)
            bframes = [BlendFrame(Camera(K, poses[i], W, H), frames[i], aligned[i][0], consistent[i],
                                  float(np.clip(rel[k], 0.25, 2.0))) for k, i in enumerate(cids)]
            world.gaussians.colors, bstats = blend_colours(world.gaussians.means, world.gaussians.colors, bframes)
            world.meta["colour_blend"] = bstats
            log(f"[fusion] colour blend: {bstats}")
    med = float(np.median([np.median(aligned[i][0][aligned[i][1]]) for i in fuse_ids]))
    world.memory = SpatialMemory(voxel=max(0.02, med / 40), far=med * 4)
    for i in ids:
        d, valid, fit = aligned[i]
        kind = "captured" if i in fuse_ids else "holdout"
        cam = Camera(K, poses[i], W, H)
        world.views.append(View(fid[i], cam, frames[i], d, valid, kind, "", {"align": fit}))
        if i in fuse_ids:
            world.memory.integrate(np.where(consistent[i], d, np.inf), consistent[i], cam, frames[i], sky=np.zeros_like(valid))
    world.meta["holdout_views"] = sorted(fid[i] for i in holdout)
    return world


def video_to_worlds(src: str, models, s, max_frames: int = 24, log=print, frames: list[np.ndarray] | None = None,
                    prep: VideoPrep | None = None, min_segment_frames: int = 6, **kw) -> list[World]:
    """An edited video can show several places; SfM cannot join them, so `video_to_world` keeps one segment.
    This reconstructs every segment of at least `min_segment_frames` input frames as its own world (one place per
    world, in video order). A segment that cannot be reconstructed is logged and skipped. Written by Claude Duet
    (video V3); `video_to_world` and its single-world contract are unchanged."""
    from dataclasses import replace
    prep = prep or VideoPrep()
    if frames is None:
        frames = load_frames(src, max_frames, candidates=prep.candidates_per_frame if prep.keyframes else None)
    from .video_prep import overlay_mask, select_keyframes
    ov = overlay_mask(frames) if prep.overlay else None
    sel = select_keyframes(frames, max_frames, ignore=ov.mask if ov is not None and ov.mask.any() else None)
    worlds = []
    for k, seg in enumerate(sel.segments):
        if len(seg) < min_segment_frames:
            log(f"[segments] segment {k + 1} (frames {seg[0]}-{seg[-1]}) is too short, skipped")
            continue
        try:
            w = video_to_world(src, models, s, max_frames=max_frames, log=log, frames=frames,
                               prep=replace(prep, segment=k if len(sel.segments) > 1 else None), **kw)
        except RuntimeError as e:
            log(f"[segments] segment {k + 1} (frames {seg[0]}-{seg[-1]}) failed: {e}")
            continue
        w.meta["segment"] = {"index": k, "of": len(sel.segments), "frames": [seg[0], seg[-1]]}
        worlds.append(w)
    if not worlds:
        raise RuntimeError("no segment of the video could be reconstructed")
    return worlds
