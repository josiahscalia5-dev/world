"""A per-region correction agent for image worlds: test each local fix on its own, keep only the ones that help.

``orbis.agents.image_correction`` picks one depth correction (or none) for a whole photo. But a photo can have one
object whose edge the depth model blurred and a wall it got right; a whole-photo choice then either leaves the
blurred edge or reshapes the good wall. This agent works on **units**, the regions each correction actually
changes:

* every **plane** (floor, each wall, table top) that ``orbis.correct.depth_planes`` would flatten, one at a time;
* every **edge segment** (connected area) that ``orbis.correct.depth_edges.snap_depth_edges`` would move.

1. **Gate.** Clean depth (flat surfaces already on their planes) is left alone, as in the whole-photo agent.
2. **Test each unit alone.** The uncorrected depth plus just that unit's change is lifted through the real
   pipeline; the unit is kept only if the world then redraws the photo at least ``unit_min_gain_db`` better and
   opens no holes at the probe cameras. Everything outside a unit is never changed by it.
3. **Combine and verify.** Two region-level results are lifted: the uncorrected depth plus every unit that helped
   ("kept"), and the whole-photo agent's choice with every unit that hurt put back to the uncorrected depth
   ("pruned": the fix stays where it works, the original stays where the fix did damage). Each must redraw the
   photo at least ``min_gain_db`` better than the uncorrected world, and the best redraw among them and the
   whole-photo choice wins. If nothing passes, the uncorrected depth is kept (roll back).

The report names every unit (plane normal and share, edge-segment size), its measured gain, and whether it was
kept. The unit map marks changed pixels 1 and pixels put back to the original 2, so a viewer can show where depth was corrected.

Why units and not superpixels: a first version picked a candidate per colour superpixel from per-pixel redraw
error. Its composite redrew the photo worse than the whole-photo choice on every one of 8 test shots, even with
feathered seams, because half an edge snapped and half not is a new error. Units are the corrections' own regions.

Honesty: the signal is a no-reference redraw of the source photo; the value of the agent is measured on held-out
cameras in ``benchmarks/correction_agent_ab.py``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace

import cv2
import numpy as np

from ..correct.depth_edges import snap_depth_edges
from ..correct.depth_planes import _plane_depth, _rays, find_planes
from ..models.backends import GeometryResult
from .image_correction import AgentConfig, _lift, correct_photo_depth, plane_noise, probe_world


@dataclass
class RegionConfig:
    base: AgentConfig = field(default_factory=AgentConfig)
    unit_min_gain_db: float = 0.1      # a single unit must improve the redraw by this much on its own
    min_gain_db: float = 0.3           # the combination must beat the uncorrected world by this much
    max_edge_units: int = 8            # largest edge segments tested (each costs one scratch lift)
    min_edge_unit_px: int = 30
    flatten_inlier_rel: float = 0.03   # as orbis.correct.depth_planes.flatten_planes


def _plane_delta(depth, ok, rays, plane, inlier_rel) -> np.ndarray:
    """The change ``flatten_planes`` would make for this one plane (same soft weight), zero elsewhere."""
    zp = _plane_depth(plane["normal"], plane["offset"], rays)
    r = np.abs(zp - depth) / np.maximum(depth, 1e-6)
    r = np.where(ok & np.isfinite(r), r, np.inf)
    w = np.clip((inlier_rel - r) / (0.5 * inlier_rel), 0, 1)
    solid = cv2.morphologyEx((w > 0.5).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)).astype(bool)
    w = np.where(cv2.dilate(solid.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool), w, 0.0)
    w = cv2.GaussianBlur(w.astype(np.float32), (0, 0), 1.5) * ok
    zp = np.where(np.isfinite(zp), zp, depth)
    return np.where(ok, w * (zp - depth), 0.0).astype(np.float32)


def _edge_units(photo, depth, valid, ok, cfg: RegionConfig):
    snapped, _ = snap_depth_edges(photo, depth, valid)
    delta = np.where(ok & np.isfinite(snapped), snapped - depth, 0.0).astype(np.float32)
    moved = np.abs(delta) > 1e-4 * np.maximum(depth, 1e-6)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(
        cv2.dilate(moved.astype(np.uint8), np.ones((3, 3), np.uint8)), connectivity=8)
    order = sorted(range(1, n), key=lambda i: -stats[i, cv2.CC_STAT_AREA])
    units = []
    for i in order[: cfg.max_edge_units]:
        m = (lab == i) & moved
        if m.sum() < cfg.min_edge_unit_px:
            continue
        x, y, w, h = (int(stats[i, k]) for k in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH,
                                                  cv2.CC_STAT_HEIGHT))
        units.append({"kind": "edge", "pixels": int(m.sum()), "box": [x, y, w, h],
                      "delta": np.where(m, delta, 0.0).astype(np.float32)})
    return units


def correct_photo_depth_regions(photo: np.ndarray, result: GeometryResult, settings, cfg: RegionConfig | None = None):
    """Returns (GeometryResult to lift, report, unit map: kept unit id + 1 per changed pixel, 0 unchanged)."""
    cfg = cfg or RegionConfig()
    b = cfg.base
    t0 = time.time()
    s = replace(settings, depth_edge_snap=False, depth_plane_flatten=False)
    depth, valid, K = result.depth, result.valid, result.K
    ok = valid & np.isfinite(depth)
    med = float(np.median(depth[ok])) if ok.any() else 3.0
    scale = b.probe_scale if b.probe_scale is not None else max(med / 3.0, 1e-3)
    cmap = np.zeros(depth.shape, np.int16)
    noise = plane_noise(depth, valid, K)
    report = {"agent": "region_correction", "version": 3, "plane_noise_rel": None if noise is None else round(noise, 5),
              "units": [], "kept": [], "chosen": "none", "reason": "", "checks": {}}

    def done(res, why):
        report["reason"] = why
        report["seconds"] = round(time.time() - t0, 2)
        return res, report, cmap

    if noise is not None and noise < b.min_plane_noise_rel:
        return done(result, f"flat surfaces already fit planes within {noise:.4f} of depth; left the depth alone")

    def measure(d):
        w, v = _lift(photo, GeometryResult(d, valid, K, result.normals, result.metric), s)
        return probe_world(w, v, photo, b, scale)

    base = measure(depth)
    if base["source_psnr"] is None:
        return done(result, "the uncorrected world does not redraw the photo; nothing to compare against")

    # units: each plane flatten would pull, and the largest edge segments snap would move
    H, W = depth.shape
    rays = _rays(K, H, W)
    d_inf = np.where(ok, depth, np.inf).astype(np.float32)
    units = []
    for p in find_planes(d_inf, valid, K):
        units.append({"kind": "plane", "normal": [round(float(x), 3) for x in p["normal"]], "share": p["share"],
                      "delta": _plane_delta(depth, ok, rays, p, cfg.flatten_inlier_rel)})
    units += _edge_units(photo, depth, valid, ok, cfg)

    kept = []
    for i, u in enumerate(units):
        sig = measure(np.where(ok, depth + u["delta"], depth).astype(depth.dtype))
        gain = None if sig["source_psnr"] is None else round(float(sig["source_psnr"] - base["source_psnr"]), 3)
        drop = round(float(base["coverage"] - sig["coverage"]), 5)
        keep = gain is not None and gain >= cfg.unit_min_gain_db and drop <= b.max_coverage_drop
        info = {k: v for k, v in u.items() if k != "delta"}
        info.update({"id": i, "gain_db": gain, "probe_coverage_drop": drop, "kept": bool(keep),
                     "changed_pixels": int((np.abs(u["delta"]) > 1e-4 * np.maximum(depth, 1e-6)).sum())})
        report["units"].append(info)
        if keep:
            kept.append(i)
    report["kept"] = kept

    # the whole-photo agent's answer, to compare against (same rules and gate)
    whole, wrep = correct_photo_depth(photo, result, settings, b)
    report["whole_photo_choice"] = wrep["chosen"]
    whole_psnr = (base["source_psnr"] if wrep["chosen"] == "none"
                  else wrep["candidates"][wrep["chosen"]]["signals"]["source_psnr"])

    # candidates for the final world, each a full lift:
    #   kept     - the uncorrected depth plus every region that helped on its own
    #   pruned   - the whole-photo choice with every region that hurt on its own put back to the uncorrected depth
    #   whole    - the whole-photo choice as it is
    finals = {}
    if kept:
        total = np.zeros(depth.shape, np.float32)
        for i in kept:
            total += units[i]["delta"]
        finals["kept"] = (np.where(ok, depth + total, depth).astype(depth.dtype), kept)
    if wrep["chosen"] != "none":
        kinds = {"snap": {"edge"}, "flatten": {"plane"}, "snap+flatten": {"edge", "plane"}}[wrep["chosen"]]
        hurt = [i for i, u in enumerate(report["units"])
                if u["kind"] in kinds and u["gain_db"] is not None and u["gain_db"] <= -cfg.unit_min_gain_db]
        if hurt:
            d = whole.depth.copy()
            for i in hurt:
                m = np.abs(units[i]["delta"]) > 1e-4 * np.maximum(depth, 1e-6)
                d[m] = depth[m]
            finals["pruned"] = (d, hurt)
    report["reverted_regions"] = finals.get("pruned", (None, []))[1]
    best_name, best_psnr, best_d = "whole", whole_psnr, None
    for name, (d, ids) in finals.items():
        cs = measure(d)
        chk = {"gain_db": None if cs["source_psnr"] is None else round(float(cs["source_psnr"] - base["source_psnr"]), 3),
               "probe_coverage_drop": round(float(base["coverage"] - cs["coverage"]), 5), "regions": ids}
        report["checks"][name] = chk
        if (chk["gain_db"] is not None and chk["gain_db"] >= cfg.min_gain_db
                and chk["probe_coverage_drop"] <= b.max_coverage_drop and cs["source_psnr"] > best_psnr):
            best_name, best_psnr, best_d = name, cs["source_psnr"], d
    if best_d is None:
        report["chosen"] = "whole:" + wrep["chosen"]
        return done(whole, f"no region-level result redrew the photo better than the whole-photo choice "
                           f"({wrep['chosen']}); used it")
    changed = np.abs(best_d - depth) > 1e-4 * np.maximum(depth, 1e-6)
    cmap[changed & ok] = 1
    if best_name == "pruned":
        for i in finals["pruned"][1]:
            cmap[np.abs(units[i]["delta"]) > 1e-4 * np.maximum(depth, 1e-6)] = 2
    report["checks"]["changed_pixel_share"] = round(float((cmap == 1).sum()) / max(int(ok.sum()), 1), 4)
    report["chosen"] = "regions:" + best_name
    return done(GeometryResult(best_d, valid, K, result.normals, result.metric),
                f"{best_name}: {report['checks'][best_name]['gain_db']:+.2f} dB over the uncorrected world, "
                f"{best_psnr - whole_psnr:+.2f} dB over the whole-photo choice ({wrep['chosen']})")


class RegionCorrectingModels:
    """Like ``image_correction.CorrectingModels``: the geometry model's output goes through the region agent.
    Reports collect in ``.reports`` and per-pixel unit maps in ``.maps``."""

    def __init__(self, models, settings, cfg: RegionConfig | None = None):
        self.models, self.settings, self.cfg = models, settings, cfg or RegionConfig()
        self.reports: list[dict] = []
        self.maps: list[np.ndarray] = []

    def get(self, task):
        m = self.models.get(task)
        if task != "geometry":
            return m
        owner = self

        class _W:
            def __call__(self, image, fov_x=None, resolution_level=7):
                r = m(image, fov_x=fov_x, resolution_level=resolution_level)
                out, rep, cmap = correct_photo_depth_regions(image, r, owner.settings, owner.cfg)
                owner.reports.append(rep)
                owner.maps.append(cmap)
                return out
        return _W()
