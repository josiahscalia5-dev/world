"""An inspection-and-correction agent for image worlds: it decides, per photo, which depth corrections to use.

Orbis has two depth corrections for a single photo, both off by default because neither helps every photo
(``benchmarks/image_accuracy.py``, DUET_CHANGES section 10):

* ``snap``: ``orbis.correct.depth_edges.snap_depth_edges`` moves the depth model's soft object edges onto the
  photo's colour edges, so lifted objects lose the stretched "curtain" that joins them to the wall behind;
* ``flatten``: ``orbis.correct.depth_planes.flatten_planes`` pulls pixels near the floor, walls and other big
  planes onto them.

With the real depth models the best choice changes from photo to photo (MoGe-2: snap +2.2 dB on one photo,
-0.6 dB on another). This agent makes the choice for each photo, without any ground truth:

1. **Inspect.** Lift the uncorrected depth into a scratch world with the real pipeline and measure it: how
   faithfully it redraws the photo from the photo's own camera (``orbis.inspect.compare_views``), how much of
   what small camera moves see is covered, and how wavy the big planes are.
2. **Plan and apply.** Build each candidate correction (snap, flatten, both) and lift it the same way.
3. **Verify.** A depth map that is wrong at object edges or on bent planes makes the mesh cut and occlude itself
   in the wrong places, and the world then redraws its own photo worse. So a candidate is kept only if its world
   redraws the photo at least ``min_source_gain_db`` better than the uncorrected world and opens no new holes at
   the **probe cameras** (small moves around the photo's camera; not the benchmark's held-out cameras).
4. **Decide or revert.** The accepted candidate with the best redraw wins; if none is accepted, the uncorrected
   depth is kept. Every candidate, signal and reason goes into the report, so a rejected correction is visible.

Why the redraw: in a signal study on 10 simulated shots (``benchmarks/correction_agent_ab.py``), stretched-triangle
area at the probes never moved (the mesher already cuts big depth jumps), while the source redraw ranked the
candidates the same way the true held-out views did in most shots. That relation is measured, not assumed: the
benchmark reports the agent's held-out result, wins and losses, against every fixed setting.

The agent never edits ``orbis.inspect`` or ``orbis.correct``; it calls them. It plugs into the image pipeline as a
wrapper around the geometry model (``CorrectingModels``), so ``image_to_world_view`` and the CLI need no change.

Honesty: the redraw is a no-reference stand-in for held-out accuracy, checked so far on simulated depth only.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from ..camera import Camera
from ..correct.depth_edges import snap_depth_edges
from ..correct.depth_planes import find_planes, flatten_planes
from ..geometry.raster import render_mesh
from ..inspect.image import compare_views
from ..models.backends import GeometryResult
from ..world import World

# probe moves in the source camera's frame (metres; yaw in degrees). Deliberately different from the benchmark's
# held-out cameras (strafe +0.25, dolly +0.3, turn +12, rise 0.15), so the agent is never tuned on the test views.
PROBES = (("strafe_left_0.2m", (-0.2, 0.0, 0.0), 0.0),
          ("back_0.25m", (0.0, 0.0, -0.25), 0.0),
          ("turn_left_10deg", (0.0, 0.0, 0.0), -10.0),
          ("lower_0.1m", (0.0, 0.1, 0.0), 0.0))

CANDIDATES = {"snap": (True, False), "flatten": (False, True), "snap+flatten": (True, True)}


@dataclass
class AgentConfig:
    candidates: tuple = ("snap", "flatten", "snap+flatten")
    min_source_gain_db: float = 0.3    # keep a candidate only if the world redraws the photo >= this much better
    max_coverage_drop: float = 0.01    # ... and it opens no more than 1 % new holes in the probe views
    # Leave depth alone when its flat surfaces are already clean: on true depth the source-redraw gain can rise
    # while the world gets worse from new viewpoints (run 1: 7 of 16 true-depth shots made worse). Measured
    # tight-plane RMS / depth: true depth 0.0016-0.0043, simulated monocular depth 0.008-0.011. Calibrated on
    # simulated rooms only; check it on real depth models before trusting it there.
    min_plane_noise_rel: float = 0.006
    stretch_ratio: float = 3.0         # diagnostics: a probe pixel is "stretched" past this area ratio
    probe_scale: float | None = None   # probe moves are scaled by median depth / 3 m (None) or by this factor
    probes: tuple = field(default=PROBES)


def _move(c2w: np.ndarray, off, yaw_deg: float, scale: float) -> np.ndarray:
    m = c2w.copy()
    m[:3, 3] = m[:3, 3] + m[:3, :3] @ (np.asarray(off, float) * scale)
    if yaw_deg:
        a = np.radians(yaw_deg)
        Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        m[:3, :3] = m[:3, :3] @ Ry
    return m


def _face_areas(verts: np.ndarray, faces: np.ndarray, cam: Camera) -> np.ndarray:
    """Projected (pixel) area of every face in ``cam``; 0 for faces behind the camera."""
    uv, z = cam.project(verts)
    a, b, c = uv[faces[:, 0]], uv[faces[:, 1]], uv[faces[:, 2]]
    area = 0.5 * np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1]))
    front = (z[faces] > 1e-6).all(1)
    return np.where(front & np.isfinite(area), area, 0.0)


class _FixedDepth:
    """A geometry 'model' that returns a given depth map: lifts a candidate through the real pipeline."""

    def __init__(self, result: GeometryResult):
        self.result = result

    def get(self, task):
        assert task == "geometry"
        return self

    def __call__(self, image, fov_x=None, resolution_level=7):
        return self.result


def plane_noise(depth, valid, K) -> float | None:
    """Relative RMS distance of plane pixels to their own best-fit plane (tight RANSAC band), a no-reference
    measure of how wavy the floor and walls are."""
    from ..correct.depth_planes import _rays
    planes = find_planes(depth, valid, K, inlier_rel=0.02, min_share=0.05)
    if not planes:
        return None
    H, W = depth.shape
    rays = _rays(K, H, W)
    ok = valid & np.isfinite(depth)
    errs = []
    for p in planes:
        den = rays @ p["normal"]
        with np.errstate(divide="ignore", invalid="ignore"):
            zp = p["offset"] / den
            r = (depth - zp) / depth
        sel = ok & np.isfinite(r) & (np.abs(r) < 0.02)
        if sel.sum() > 50:
            errs.append(r[sel])
    if not errs:
        return None
    e = np.concatenate(errs)
    return float(np.sqrt(np.mean(e ** 2)))


def probe_world(world: World, view, photo: np.ndarray, cfg: AgentConfig, scale: float) -> dict:
    """No-reference signals of one lifted world: source redraw, stretched share and coverage at the probes."""
    mesh = world.mesh
    cam = view.camera
    src_rgb, _, src_m, _ = render_mesh(mesh.verts, mesh.faces, mesh.colors, cam)
    src8 = (np.clip(src_rgb, 0, 1) * 255 + 0.5).astype(np.uint8)
    rep = compare_views(photo, src8, coverage=src_m)
    a_src = _face_areas(mesh.verts, mesh.faces, cam)
    probes = {}
    for name, off, yaw in cfg.probes:
        pc = Camera(cam.K, _move(cam.c2w, off, yaw, scale), cam.width, cam.height)
        _, _, m, fid = render_mesh(mesh.verts, mesh.faces, mesh.colors, pc)
        a_p = _face_areas(mesh.verts, mesh.faces, pc)
        ratio = a_p / np.maximum(a_src, 1e-3)
        stretched = np.zeros_like(m)
        stretched[m] = ratio[fid[m]] > cfg.stretch_ratio
        probes[name] = {"stretched_share": round(float(stretched.sum()) / max(int(m.sum()), 1), 5),
                        "coverage": round(float(m.mean()), 5)}
    return {"source_psnr": rep["psnr"], "source_score": rep["score"],
            "stretched_share": round(float(np.mean([p["stretched_share"] for p in probes.values()])), 5),
            "coverage": round(float(np.mean([p["coverage"] for p in probes.values()])), 5),
            "probes": probes}


def _lift(photo, result: GeometryResult, settings):
    from ..pipelines.core import image_to_world_view
    w = World({"mode": "agent_scratch"})
    v = image_to_world_view(w, photo, _FixedDepth(result), settings)
    return w, v


def correct_photo_depth(photo: np.ndarray, result: GeometryResult, settings, cfg: AgentConfig | None = None):
    """Runs the agent on one photo's geometry result. Returns (GeometryResult to lift, report)."""
    from dataclasses import replace
    cfg = cfg or AgentConfig()
    t0 = time.time()
    # the scratch lifts must not apply the corrections themselves: the agent decides
    s = replace(settings, depth_edge_snap=False, depth_plane_flatten=False)
    depth, valid, K = result.depth, result.valid, result.K
    ok = valid & np.isfinite(depth)
    med = float(np.median(depth[ok])) if ok.any() else 3.0
    scale = cfg.probe_scale if cfg.probe_scale is not None else max(med / 3.0, 1e-3)

    # 1. inspect the uncorrected world
    w0, v0 = _lift(photo, result, s)
    base = probe_world(w0, v0, photo, cfg, scale)
    noise = plane_noise(depth, valid, K)
    findings = {"source_psnr": base["source_psnr"], "source_score": base["source_score"],
                "probe_coverage": base["coverage"], "stretched_share": base["stretched_share"],
                "plane_noise_rel": None if noise is None else round(noise, 5)}
    report = {"agent": "image_correction", "version": 3, "probe_scale_m": round(scale, 4), "findings": findings,
              "plan": list(cfg.candidates), "candidates": {}, "chosen": "none", "reason": ""}
    if base["source_psnr"] is None:
        report["reason"] = "the uncorrected world does not redraw the photo at all; nothing to compare against"
        report["seconds"] = round(time.time() - t0, 2)
        return result, report
    if noise is not None and noise < cfg.min_plane_noise_rel:
        report["plan"] = []
        report["reason"] = (f"flat surfaces already fit planes within {noise:.4f} of depth (below "
                            f"{cfg.min_plane_noise_rel}); left the depth alone")
        report["seconds"] = round(time.time() - t0, 2)
        return result, report

    # 2-3. build every candidate, lift it through the real pipeline and measure the same signals
    best_name, best_res, best_psnr = None, None, None
    for name in cfg.candidates:
        snap, flat = CANDIDATES[name]
        d = depth
        info = {}
        if snap:
            d, info["snap"] = snap_depth_edges(photo, d, valid)
        if flat:
            d, info["flatten"] = flatten_planes(d, valid, K)
        cand = GeometryResult(d, valid, K, result.normals, result.metric)
        w, v = _lift(photo, cand, s)
        sig = probe_world(w, v, photo, cfg, scale)
        n2 = plane_noise(d, valid, K)
        gain = None if sig["source_psnr"] is None else round(float(sig["source_psnr"] - base["source_psnr"]), 3)
        checks = {"source_gain_db": gain,
                  "probe_coverage_drop": round(float(base["coverage"] - sig["coverage"]), 5),
                  "plane_noise_rel": None if n2 is None else round(n2, 5)}
        # 4. verify: the corrected world must redraw the photo clearly better and open no holes nearby
        accepted = (gain is not None and gain >= cfg.min_source_gain_db
                    and checks["probe_coverage_drop"] <= cfg.max_coverage_drop)
        report["candidates"][name] = {"signals": {k: sig[k] for k in ("source_psnr", "coverage")},
                                      "checks": checks, "accepted": bool(accepted), "info": info}
        if accepted and (best_psnr is None or sig["source_psnr"] > best_psnr):
            best_name, best_res, best_psnr = name, cand, sig["source_psnr"]
    if best_name is None:
        report["reason"] = (f"no candidate redrew the photo at least {cfg.min_source_gain_db} dB better without "
                            "opening holes; kept the uncorrected depth")
        report["seconds"] = round(time.time() - t0, 2)
        return result, report
    report["chosen"] = best_name
    report["reason"] = (f"{best_name} redrew the photo best ({report['candidates'][best_name]['checks']['source_gain_db']:+.2f} dB) "
                        "and opened no holes at the probe cameras")
    report["seconds"] = round(time.time() - t0, 2)
    return best_res, report


class CorrectingModels:
    """Wraps a model manager so the geometry model's output for each photo goes through the agent first.

    ``image_to_world_view(world, photo, CorrectingModels(models, settings), settings)`` builds the world from the
    depth the agent chose; the reports collect in ``.reports`` (and should be stored in ``world.meta``)."""

    def __init__(self, models, settings, cfg: AgentConfig | None = None):
        self.models, self.settings, self.cfg = models, settings, cfg or AgentConfig()
        self.reports: list[dict] = []

    def get(self, task):
        m = self.models.get(task)
        if task != "geometry":
            return m
        return _Wrapped(m, self)


class _Wrapped:
    def __init__(self, model, owner: CorrectingModels):
        self.model, self.owner = model, owner

    def __call__(self, image, fov_x=None, resolution_level=7):
        r = self.model(image, fov_x=fov_x, resolution_level=resolution_level)
        out, rep = correct_photo_depth(image, r, self.owner.settings, self.owner.cfg)
        self.owner.reports.append(rep)
        return out
