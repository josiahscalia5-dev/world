"""Automated quality evaluation. Every number here is computed, never estimated by hand.

Groups:
  fidelity     - Gaussian render at each posed view vs that view's image (PSNR/SSIM)
  coverage     - fraction of pixels covered when viewing the world from probe cameras
  geometry     - mesh topology/repair statistics
  splats       - floater ratio, scale statistics
  alignment    - SigLIP text-image agreement of novel renders vs the prompt
  consistency  - expansion seam errors recorded during generation
  gt           - (benchmarks only) depth/pose/Chamfer errors against ground truth
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from ..camera import Camera, yaw_pitch_pose
from ..geometry.mesh_ops import mesh_stats
from ..geometry.raster import render_gaussians, render_mesh
from ..world import LABEL_SKY, World


def psnr_ssim(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None) -> tuple[float, float]:
    a = a.astype(np.float64) / (255.0 if a.dtype == np.uint8 else 1.0)
    b = b.astype(np.float64) / (255.0 if b.dtype == np.uint8 else 1.0)
    if mask is None:
        mask = np.ones(a.shape[:2], bool)
    p = peak_signal_noise_ratio(a[mask], b[mask], data_range=1.0) if mask.any() else float("nan")
    s = structural_similarity(a, b, channel_axis=2, data_range=1.0)
    return float(p), float(s)


def fidelity(world: World, max_views: int = 8) -> dict:
    rows = []
    for v in [v for v in world.views if v.kind != "holdout"][:max_views]:
        rgb, _, alpha = render_gaussians(world.gaussians, v.camera)
        p, s = psnr_ssim(v.image, rgb)
        rows.append({"view": v.id, "kind": v.kind, "psnr": round(p, 2), "ssim": round(s, 4),
                     "alpha_cov": round(float((alpha > 0.5).mean()), 4)})
    return {"per_view": rows, "psnr_mean": round(float(np.mean([r["psnr"] for r in rows])), 2) if rows else None,
            "ssim_mean": round(float(np.mean([r["ssim"] for r in rows])), 4) if rows else None}


def probe_cameras(world: World, n_yaw: int = 8, pitches=(0.0,), step: float = 0.0) -> list[Camera]:
    base = world.views[0].camera
    cams = []
    for p in pitches:
        for y in np.linspace(0, 360, n_yaw, endpoint=False):
            pose = base.c2w @ yaw_pitch_pose([0, 0, 0], float(y), float(p))
            if step:
                pose = pose.copy()
                pose[:3, 3] += pose[:3, 2] * step
            cams.append(base.with_pose(pose))
    return cams


def scene_scale(world: World) -> float:
    v = world.views[0]
    d = v.depth[v.valid & np.isfinite(v.depth)]
    return float(np.median(d)) if d.size else 3.0


def probe_suite(world: World, move_frac: float = 0.35, max_move: float = 2.0) -> list[tuple[str, Camera]]:
    """Standard QC probes: 8 horizon yaws, 8 tilted (+-40 deg), both poles, and walk probes
    (4 directions, looking along and against the motion) placed only in carved free space.
    The same suite measures completeness before/after any change, so numbers are comparable."""
    from ..memory.spatial_memory import FREE
    base = world.views[0].camera
    out = []
    for y in range(0, 360, 45):
        out.append((f"rot_y{y}_p0", base.with_pose(base.c2w @ yaw_pitch_pose([0, 0, 0], y, 0))))
    for p in (40, -40):
        for y in (0, 90, 180, 270):
            out.append((f"rot_y{y}_p{p}", base.with_pose(base.c2w @ yaw_pitch_pose([0, 0, 0], y, p))))
    for p in (90, -90):
        out.append((f"rot_p{p}", base.with_pose(base.c2w @ yaw_pitch_pose([0, 0, 0], 0, p))))
    r = min(max_move, move_frac * scene_scale(world))
    for name, y in (("fwd", 0), ("right", 90), ("back", 180), ("left", 270)):
        a = np.radians(y)
        pos = np.array([np.sin(a) * r, 0.0, np.cos(a) * r])
        cw = base.c2w @ yaw_pitch_pose(pos, y, 0)
        if world.memory is not None and world.memory.state(cw[:3, 3][None])[0] != FREE:
            continue
        out.append((f"move_{name}_{r:.2f}m_look_along", base.with_pose(cw)))
        out.append((f"move_{name}_{r:.2f}m_look_back", base.with_pose(base.c2w @ yaw_pitch_pose(pos, y + 180, -10))))
    return out


def hole_fraction(world: World, cam: Camera, res: int = 128, open_px: int = 1, solid_only: bool = False) -> float:
    """Fraction of a (low-res) mesh render with no surface at all (black in a viewer).
    solid_only=True ignores hidden background layers (counts them as holes)."""
    c = cam.resized(res, max(8, int(round(res * cam.height / cam.width))))
    m = world.mesh
    if not m.n_faces:
        return 1.0
    if solid_only:
        from ..pipelines.core import solid_faces
        faces = solid_faces(world)
    else:
        faces = m.faces
    _, _, mask, _ = render_mesh(m.verts, faces, m.colors, c)
    holes = ~mask
    if open_px:
        import cv2
        holes = cv2.morphologyEx(holes.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2 * open_px + 1,) * 2, np.uint8)).astype(bool)
    return float(holes.mean())


def completeness(world: World, res: int = 160) -> dict:
    """Completeness over the standard probe suite: mean/min covered fraction + worst probes."""
    probes = probe_suite(world)
    rows = [(n, 1.0 - hole_fraction(world, c, res, open_px=0)) for n, c in probes]
    solid = np.array([1.0 - hole_fraction(world, c, res, open_px=0, solid_only=True) for _, c in probes])
    cov = np.array([c for _, c in rows])
    worst = sorted(rows, key=lambda t: t[1])[:5]
    return {"n_probes": len(rows), "coverage_mean": round(float(cov.mean()), 4), "coverage_min": round(float(cov.min()), 4),
            "solid_coverage_mean": round(float(solid.mean()), 4), "solid_coverage_min": round(float(solid.min()), 4),
            "probes_ge_99": int((cov >= 0.99).sum()), "worst": [(n, round(c, 3)) for n, c in worst],
            "per_probe": {n: round(c, 4) for n, c in rows}}


def coverage(world: World, cams: list[Camera] | None = None) -> dict:
    cams = cams or probe_cameras(world)
    m = world.mesh
    covs, geo = [], []
    for c in cams:
        _, _, mask, fid = render_mesh(m.verts, m.faces, m.colors, c)
        covs.append(float(mask.mean()))
        non_sky = mask.copy()
        if m.n_faces:
            non_sky[mask] = m.face_label[fid[mask]] != LABEL_SKY
        geo.append(float(non_sky.mean()))
    return {"n_probes": len(cams), "coverage_mean": round(float(np.mean(covs)), 4), "coverage_min": round(float(np.min(covs)), 4),
            "per_probe": [round(c, 3) for c in covs], "non_sky_mean": round(float(np.mean(geo)), 4)}


def splat_stats(world: World, sample: int = 100_000) -> dict:
    g = world.gaussians
    if not len(g):
        return {"count": 0}
    ns = g.label != LABEL_SKY
    pts = g.means[ns]
    if len(pts) > sample:
        pts = pts[np.random.default_rng(0).choice(len(pts), sample, replace=False)]
    d, _ = cKDTree(pts).query(pts, k=5)
    md = d[:, 1:].mean(1)
    # local floater test: neighbour distance far above what is typical at that depth
    rng = np.linalg.norm(pts - world.views[0].camera.center, axis=1)
    rel = md / np.maximum(rng, 1e-6)
    thr = 10 * np.median(rel)
    return {"count": int(len(g)), "sky": int((~ns).sum()), "floater_frac": round(float((rel > thr).mean()), 5),
            "scale_median": float(np.median(g.scales[ns].max(1))) if ns.any() else None}


def text_alignment(world: World, prompt: str, models, cams: list[Camera] | None = None) -> dict:
    if not prompt:
        return {}
    cams = cams or probe_cameras(world, n_yaw=4)
    imgs = []
    for c in cams:
        rgb, _, _ = render_gaussians(world.gaussians, c, bg=(0.5, 0.5, 0.5))
        imgs.append((np.clip(rgb, 0, 1) * 255).astype(np.uint8))
    key = world.views[0].image
    sc = models.get("score")
    p = sc(imgs + [key], [prompt])[:, 0]
    emb = sc.image_embed(imgs + [key])
    style = emb[:-1] @ emb[-1]
    return {"siglip_prob_novel_mean": round(float(p[:-1].mean()), 4), "siglip_prob_keyframe": round(float(p[-1]), 4),
            "style_consistency_vs_keyframe": round(float(style.mean()), 4)}


def consistency(world: World) -> dict:
    records = world.meta.get("expansion", [])
    exp = [e for e in records if e.get("accepted")]
    rejected = sum(not e.get("accepted") and not e.get("skipped") and e.get("note") != "nothing to reveal"
                   for e in records)
    summary = {"accepted_steps": len(exp), "rejected_attempts": rejected,
               "soft_accepted_steps": sum(bool(e.get("soft_accept")) for e in exp),
               "seam_vacuous_steps": sum(bool(e.get("seam_vacuous")) for e in exp)}
    # a view whose holes touch only sky has no depth seam: its 0.0 is not a measurement
    measured = [e for e in exp if not e.get("seam_vacuous")]
    if not measured:
        return summary
    se = [e["seam_rel_err"] for e in measured]
    return {**summary, "seam_rel_err_median": round(float(np.median(se)), 4),
            "seam_rel_err_max": round(float(np.max(se)), 4)}


def holdout(world: World) -> dict:
    """Novel-view accuracy on real frames that were withheld from fusion (video-to-world)."""
    ids = set(world.meta.get("holdout_views", []))
    rows = []
    for v in world.views:
        if v.id not in ids:
            continue
        rgb, _, alpha = render_gaussians(world.gaussians, v.camera)
        p, s = psnr_ssim(v.image, rgb)
        mr, _, mm, _ = render_mesh(world.mesh.verts, world.mesh.faces, world.mesh.colors, v.camera)
        pm, sm = psnr_ssim(v.image, mr)
        rows.append({"view": v.id, "splat_psnr": round(p, 2), "splat_ssim": round(s, 4), "mesh_psnr": round(pm, 2),
                     "mesh_ssim": round(sm, 4), "splat_cov": round(float((alpha > 0.5).mean()), 4), "mesh_cov": round(float(mm.mean()), 4)})
    if not rows:
        return {}
    return {"per_view": rows, **{f"{k}_mean": round(float(np.mean([r[k] for r in rows])), 4)
                                for k in ("splat_psnr", "splat_ssim", "mesh_psnr", "mesh_ssim", "splat_cov", "mesh_cov")}}


def splat_provenance(world: World, rel_tol: float = 1e-3) -> dict:
    """Surface splats of a generated world are lifted from exactly one saved view, so each must lie
    on the depth map of the view whose id it carries. Splats that do not are content no saved view
    explains: leftovers of a rejected expansion (the pre-patch truncation rollback kept such splats
    under a reused view id), or splats moved by an edit. Orphans carry an id no view has."""
    from ..geometry.backproject import depth_to_points
    from ..world import LABEL_NONE
    g = world.gaussians
    surface = g.label == LABEL_NONE
    ids = np.array([v.id for v in world.views], np.int64)
    orphans = int((surface & ~np.isin(g.view_id, ids)).sum())
    n, bad, per_view = 0, 0, {}
    for v in world.views:
        m = np.nonzero(surface & (g.view_id == v.id))[0]
        if not len(m):
            continue
        P = depth_to_points(np.where(v.valid, v.depth, 1.0).astype(np.float32), v.camera).reshape(-1, 3)
        pix = g.pix[m]
        exp = P[pix]
        dist = np.linalg.norm(exp - v.camera.c2w[:3, 3], axis=1)
        b = ~v.valid.reshape(-1)[pix] | (np.linalg.norm(g.means[m] - exp, axis=1) > rel_tol * np.maximum(dist, 1e-6))
        n += len(m)
        if b.any():
            bad += int(b.sum())
            per_view[int(v.id)] = int(b.sum())
    return {"surface_splats": n + orphans, "inconsistent": bad, "orphans": orphans,
            "inconsistent_frac": round(bad / max(n + orphans, 1), 6), "per_view": per_view}


def orientation_plausibility(world: World, mins: dict | None = None, min_pitch: float = 30.0) -> dict:
    """Steep generated views (|pitch| >= min_pitch against the level keyframe): share of each
    view's own new geometry (pixels its surface splats came from) that faces the expected way -
    up for a floor or the ground, down for a ceiling. Rooms or windows painted into a floor view
    show up as low shares (STATUS 5.5). Thresholds as in the expansion orientation gate."""
    from ..geometry.backproject import ORIENT_MIN, orientation_fractions, surface_normals
    from ..world import LABEL_NONE
    mins = mins or ORIENT_MIN
    if not world.views:
        return {"n_views": 0, "below_threshold": 0, "views": []}
    up = -world.views[0].camera.c2w[:3, 1]
    scene_type = (world.meta.get("plan") or {}).get("scene_type", world.meta.get("scene_type", "interior"))
    g = world.gaussians
    rows = []
    for v in world.views[1:]:
        pitch = float(np.degrees(np.arcsin(np.clip(float(v.camera.forward @ up), -1.0, 1.0))))
        if abs(pitch) < min_pitch or (scene_type != "interior" and pitch > 0):
            continue
        surface = ("floor" if pitch < 0 else "ceiling") if scene_type == "interior" else "ground"
        key = "pole" if scene_type == "interior" and abs(pitch) >= 60 else surface
        H, W = v.depth.shape
        new = np.zeros(H * W, bool)
        new[g.pix[(g.view_id == v.id) & (g.label == LABEL_NONE)]] = True
        if not new.any():
            continue
        o = orientation_fractions(surface_normals(v.depth, v.valid, v.camera), new.reshape(H, W), up if pitch < 0 else -up)
        rows.append({"view": int(v.id), "pitch": round(pitch, 1), "surface": surface, "threshold_key": key,
                     "frac": round(o["up"], 4), "min": mins[key], "pass": bool(o["up"] >= mins[key])})
    by = {}
    for r in rows:
        by.setdefault(r["surface"], []).append(r["frac"])
    return {"n_views": len(rows), "below_threshold": sum(not r["pass"] for r in rows),
            "mean_by_surface": {k: round(float(np.mean(v)), 4) for k, v in by.items()}, "views": rows}


def evaluate(world: World, models=None, prompt: str = "") -> dict:
    captured = world.meta.get("mode") == "video-to-world"
    rep = {
        "fidelity": fidelity(world),
        "coverage": coverage(world, [v.camera for v in world.views] if captured else None),
        "geometry": mesh_stats(world.mesh),
        "splats": splat_stats(world),
        "consistency": consistency(world),
    }
    if captured:
        rep["holdout"] = holdout(world)
    else:
        rep["completeness"] = completeness(world)
        rep["provenance"] = splat_provenance(world)
        rep["orientation"] = orientation_plausibility(world)
    if world.memory is not None:
        rep["memory"] = world.memory.stats()
    if models is not None and prompt:
        try:
            rep["alignment"] = text_alignment(world, prompt, models)
        except Exception as ex:
            rep["alignment"] = {"error": str(ex)}
    return rep


DEFAULT_GATES = {
    "fidelity.psnr_mean": (">=", 24.0),
    "coverage.coverage_mean": (">=", 0.80),
    "completeness.coverage_mean": (">=", 0.95),
    "splats.floater_frac": ("<=", 0.02),
    "consistency.seam_rel_err_max": ("<=", 0.15),
}


def quality_gate(report: dict, gates: dict | None = None) -> dict:
    gates = gates or DEFAULT_GATES
    res = {}
    for k, (op, thr) in gates.items():
        a, b = k.split(".")
        v = report.get(a, {}).get(b)
        if v is None:
            res[k] = {"value": None, "pass": None}
            continue
        ok = v >= thr if op == ">=" else v <= thr
        res[k] = {"value": v, "threshold": f"{op} {thr}", "pass": bool(ok)}
    return {"checks": res, "pass": all(r["pass"] is not False for r in res.values())}
