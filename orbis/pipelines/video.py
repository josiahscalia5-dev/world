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


def run_sfm(frames: list[np.ndarray], work: Path, log=print, mask: np.ndarray | None = None):
    """COLMAP SfM on the frames. `mask` (H, W; True = overlay) keeps features out of static overlays."""
    import pycolmap
    img_dir = work / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    for i, f in enumerate(frames):
        Image.fromarray(f).save(img_dir / f"{i:04d}.png")
    db = work / "db.db"
    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = "PINHOLE"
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
    recs = pycolmap.incremental_mapping(db, img_dir, work / "sparse")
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


def video_to_world(src: str, models, s, max_frames: int = 24, holdout_every: int = 6, tsdf_dim: int = 192,
                   log=print, stage=None, frames: list[np.ndarray] | None = None,
                   depth_field: bool = False, prep: VideoPrep | None = None) -> World:
    """With `prep` (video_prep.VideoPrep), frames are prepared first: keyframes (blur, pauses, cuts), static
    overlays masked out of SfM and of every fused pixel, and per-frame exposure divided out after SfM. Blurred
    frames kept only to fill the frame budget (prep report "geometry_only") add depth but no splat colour or
    texture, and are never held out. View ids stay the input frame numbers."""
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
    work = Path(tempfile.mkdtemp(prefix="orbis_sfm_"))
    try:
        with st("sfm"):
            poses, K, sparse, pts, cols = run_sfm(frames, work, log, mask=overlay)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    # tracking quality report + outlier filter (Claude Duet, Precision AI): bad matches would otherwise pull the
    # depth correction and the exposure gains off
    from ..inspect.sfm import filter_sparse_outliers, sfm_findings
    sfm_q = sfm_findings(poses, K, sparse, len(frames), (W, H))
    sparse, filt = filter_sparse_outliers(poses, K, sparse)
    sfm_q["outliers_removed"] = filt["removed"]
    log(f"[sfm] reprojection median {sfm_q['reproj_px_median']} px, ray angle median {sfm_q['tri_angle_deg_median']} deg, "
        f"{filt['removed']} outlier points dropped" + "".join(f"; {i['kind']}" for i in sfm_q["issues"]))
    ids = sorted(poses)
    if prep is not None and prep.exposure:
        gains = exposure_gains(frames, sparse)
        frames = apply_gains(frames, gains)
        prep_info["exposure_gain_range"] = [round(float(gains.min()), 4), round(float(gains.max()), 4)]
        log(f"[prep] exposure gains {gains.min():.3f}-{gains.max():.3f} divided out")
    scene = np.ones((H, W), bool) if overlay is None else ~overlay
    geo_only = set(prep_info.get("geometry_only", [])) if prep_info else set()
    colour = {i: fid[i] not in geo_only for i in range(len(frames))}  # blurred fill frames give depth only
    # world frame := first registered camera (OpenCV), as everywhere else in orbis
    T0 = np.linalg.inv(poses[ids[0]])
    poses = {i: T0 @ poses[i] for i in ids}
    sparse = {i: (uv, xyz @ T0[:3, :3].T + T0[:3, 3], pid) for i, (uv, xyz, pid) in sparse.items()}
    geo = models.get("geometry")
    fov_x = float(np.degrees(2 * np.arctan(0.5 * W / K[0, 0])))
    preds, ratios = {}, []
    with st("geometry:frames"):
        for i in ids:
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

    world = World({"mode": "video-to-world", "source": str(src), "frames": len(frames), "registered": len(ids),
                   "metric_scale": metric, "fov_x": fov_x, "scene_type": "captured",
                   "sfm_quality": {k: v for k, v in sfm_q.items() if k != "reproj_px_per_frame"}})
    aligned = {}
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
