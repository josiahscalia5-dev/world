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
    exp = [e for e in world.meta.get("expansion", []) if e.get("accepted")]
    if not exp:
        return {"accepted_steps": 0}
    se = [e["seam_rel_err"] for e in exp]
    return {"accepted_steps": len(exp), "seam_rel_err_median": round(float(np.median(se)), 4),
            "seam_rel_err_max": round(float(np.max(se)), 4),
            "rejected_attempts": len([e for e in world.meta.get("expansion", []) if not e.get("accepted") and e.get("note") == ""])}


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
