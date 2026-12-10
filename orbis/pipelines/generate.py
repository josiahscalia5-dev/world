"""Text-to-world and image-to-world, with planner-driven, quality-gated world expansion."""

from __future__ import annotations

import time

import numpy as np
from PIL import Image

from ..planner.scene_planner import ScenePlan, ScenePlanner
from ..world import World
from .core import Settings, expand_view, image_to_world_view


def _snap8(image: np.ndarray, max_side: int = 640) -> np.ndarray:
    """Resize so the long side <= max_side and both sides are multiples of 8 (diffusion-friendly)."""
    H, W = image.shape[:2]
    s = min(1.0, max_side / max(H, W))
    nw, nh = max(64, int(round(W * s / 8)) * 8), max(64, int(round(H * s / 8)) * 8)
    if (nw, nh) == (W, H):
        return image
    return np.asarray(Image.fromarray(image).resize((nw, nh), Image.LANCZOS))


def expand_world(world: World, plan: ScenePlan, models, s: Settings, steps: int, retries: int = 1,
                 log=print, stage=None) -> list[dict]:
    """Planner-driven expansion: pick the next-best view from spatial memory, inpaint+fuse,
    gate on seam quality; on failure, retry with a new seed, then try another view."""
    planner = ScenePlanner(models)
    base = world.views[0].camera
    used: set = set(world.meta.get("used_view_keys", []))
    records = []
    for step in range(steps):
        key, cam, table = planner.next_view(plan, world.memory, base, used)
        if cam is None:
            log(f"[expand] step {step}: no candidate with enough overlap remains; stopping")
            break
        used.add(key)
        hint = planner.direction_hint(key, plan.scene_type)
        best = None
        for attempt in range(retries + 1):
            seed = plan.seed + 1000 * (step + 1) + attempt
            snap = (len(world.gaussians), world.mesh, len(world.views))
            ctx = stage(f"expand:{key}") if stage else _null()
            with ctx:
                r = expand_view(world, cam, plan.keyframe_prompt or plan.prompt, models, s, seed=seed, hint=hint)
            rec = {"step": step, "view_key": key, "attempt": attempt, "seed": seed, "hole_frac": round(r.hole_frac, 4),
                   "seam_rel_err": round(r.seam_rel_err, 4), "accepted": r.accepted, "seconds": round(r.seconds, 1),
                   "note": r.note, "reveal_pred": next((t["reveal"] for t in table if t["key"] == key), None)}
            records.append(rec)
            log(f"[expand] {key} attempt {attempt}: hole={r.hole_frac:.3f} seam_err={r.seam_rel_err:.3f} "
                f"{'ACCEPT' if r.accepted else 'REJECT'} ({r.seconds:.1f}s) {r.note}")
            if r.view is None or r.accepted:
                best = r
                break
            # rejected: roll back this attempt (views/gaussians/mesh appended at the end)
            _rollback(world, *snap)
        if best is None:
            log(f"[expand] {key}: all attempts rejected by the seam quality gate")
    world.meta["used_view_keys"] = sorted(used)
    world.meta.setdefault("expansion", []).extend(records)
    return records


def _attempt(world: World, key: str, cam, prompt: str, hint: str, models, s: Settings, seed0: int, retries: int,
             records: list, log, stage, phase: str = "", min_hole_frac: float = 0.01) -> bool:
    """One gated expansion with retries (new seed) and rollback of rejected attempts."""
    for attempt in range(retries + 1):
        seed = seed0 + attempt
        snap = (len(world.gaussians), world.mesh, len(world.views))
        with (stage(f"expand:{key}") if stage else _null()):
            r = expand_view(world, cam, prompt, models, s, seed=seed, hint=hint, min_hole_frac=min_hole_frac)
        rec = {"phase": phase, "view_key": key, "attempt": attempt, "seed": seed, "hole_frac": round(r.hole_frac, 4),
               "seam_rel_err": round(r.seam_rel_err, 4), "accepted": r.accepted, "seconds": round(r.seconds, 1),
               "note": r.note}
        if r.view is not None:
            rec.update({k: r.view.meta[k] for k in ("color_seam_before", "color_seam_after") if k in r.view.meta})
        records.append(rec)
        log(f"[{phase or 'expand'}] {key} attempt {attempt}: hole={r.hole_frac:.3f} seam_err={r.seam_rel_err:.3f} "
            f"{'ACCEPT' if r.accepted else 'REJECT'} ({r.seconds:.1f}s) {r.note}")
        if r.view is None:
            return False
        if r.accepted:
            return True
        if attempt == retries and r.seam_rel_err <= s.seam_soft_max:
            # last attempt: keep a near-miss (the harmonic correction already makes the seam
            # continuous) instead of leaving a permanent hole; it is flagged in the report
            rec["accepted"] = True
            rec["soft_accept"] = True
            log(f"[{phase or 'expand'}] {key}: soft-accepted (seam {r.seam_rel_err:.3f} <= {s.seam_soft_max})")
            return True
        _rollback(world, *snap)
    log(f"[{phase or 'expand'}] {key}: all attempts rejected by the seam quality gate")
    return False


def complete_world(world: World, plan: ScenePlan, models, s: Settings, max_steps: int = 40, retries: int = 2,
                   walk_steps: int = 4, repair_steps: int = 4, min_hole: float = 0.02, max_hole: float = 0.85,
                   log=print, stage=None) -> list[dict]:
    """Build a *complete* world around the keyframe: full horizon ring (alternating sides),
    floor/ground and ceiling/sky rings, poles, then walk-in views from carved free space to
    fill disocclusions, then an automatic QC repair loop driven by the probe suite.
    Each candidate is scored by the exact fraction of empty pixels in a mesh render, so
    covered directions are skipped and nothing is generated twice."""
    from ..camera import Camera, yaw_pitch_pose
    from ..qc.metrics import hole_fraction, probe_suite, scene_scale

    base = world.views[0].camera
    fov = max(base.fov_x, s.expand_fov_min)
    ecam = Camera.from_fov(fov, base.width, base.height)
    prompt = plan.keyframe_prompt or plan.prompt
    used: set = set(world.meta.get("used_view_keys", []))
    records: list[dict] = []
    steps = 0

    def run(phase, key, cam, hint, seed0):
        nonlocal steps
        ok = _attempt(world, key, cam, prompt, hint, models, s, seed0, retries, records, log, stage, phase)
        steps += 1
        used.add(key)
        return ok

    # phase 1: sphere coverage from the origin --------------------------------------------
    queue = list(ScenePlanner.coverage_schedule(plan.scene_type, ecam.fov_x, ecam.fov_y))
    deferred = set()
    while queue and steps < max_steps:
        phase, key, yaw, pitch = queue.pop(0)
        if key in used:
            continue
        cam = ecam.with_pose(base.c2w @ yaw_pitch_pose([0, 0, 0], yaw, pitch))
        h = hole_fraction(world, cam, solid_only=True)
        if h < min_hole:
            log(f"[{phase}] {key}: already covered (holes {h:.3f}) - skipped")
            used.add(key)
            continue
        if h > max_hole and key not in deferred:
            deferred.add(key)
            queue.append((phase, key, yaw, pitch))  # retry once neighbours exist (needs context)
            continue
        run(phase, key, cam, ScenePlanner.direction_hint(key, plan.scene_type), plan.seed + 1000 * (steps + 1))

    # phase 2: walk-in views from free space (disocclusions behind objects) -----------------
    scale = scene_scale(world)
    for i in range(walk_steps):
        if steps >= max_steps:
            break
        best = (0.0, None, None)
        for p in ScenePlanner.walk_positions(world.memory, base, scale):
            for yaw in range(0, 360, 60):
                for pitch in (0, -25):
                    key = f"walk{np.round(p, 2).tolist()}_yaw{yaw}_pitch{pitch}"
                    if key in used:
                        continue
                    cam = ecam.with_pose(base.c2w @ yaw_pitch_pose(np.linalg.inv(base.c2w[:3, :3]) @ (p - base.center), yaw, pitch))
                    h = hole_fraction(world, cam, res=96, solid_only=True)
                    if min_hole <= h <= max_hole and h > best[0]:
                        best = (h, key, cam)
        if best[1] is None:
            log("[walk] no walk-in view with holes remains")
            break
        run("walk", best[1], best[2], ScenePlanner.direction_hint(best[1], plan.scene_type), plan.seed + 50_000 + i)

    # phase 3: automatic QC repair - worst probe of the standard suite ---------------------
    for i in range(repair_steps):
        if steps >= max_steps:
            break
        probes = [(n, c) for n, c in probe_suite(world) if f"repair:{n}" not in used]
        scored = sorted(((hole_fraction(world, c, solid_only=True), n, c) for n, c in probes), key=lambda t: -t[0])
        scored = [t for t in scored if 0.01 <= t[0] <= max_hole]
        if not scored:
            log("[repair] all QC probes covered")
            break
        h, n, c = scored[0]
        log(f"[repair] worst probe {n}: holes {h:.3f}")
        run("repair", f"repair:{n}", c.with_pose(c.c2w) if c.fov_x >= fov else ecam.with_pose(c.c2w),
            ScenePlanner.direction_hint(n.replace("rot_y", "yaw").replace("_p", "_pitch"), plan.scene_type),
            plan.seed + 90_000 + i)
    world.meta["used_view_keys"] = sorted(used)
    world.meta.setdefault("expansion", []).extend(records)
    world.meta["completion"] = {"steps": steps, "fov_expand": round(fov, 2)}
    return records


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _rollback(world: World, n_g: int, mesh, n_views: int):
    world.gaussians = world.gaussians.subset(slice(0, n_g))
    world.mesh = mesh
    world.views = world.views[:n_views]
    # spatial memory is conservative: a rejected view's free-space carving is kept but its
    # occupancy is dropped by rebuilding from the remaining views
    from ..memory.spatial_memory import SpatialMemory
    old = world.memory
    world.memory = SpatialMemory(old.voxel, old.far)
    world.memory.anchors = old.anchors
    for v in world.views:
        world.memory.integrate(v.depth, v.valid, v.camera, v.image, sky=~v.valid)


def image_to_world(image: np.ndarray, models, s: Settings | None = None, prompt: str = "", expand_steps: int = 0,
                   seed: int = 0, log=print, stage=None, fov_x: float | None = None,
                   complete: bool = True) -> tuple[World, ScenePlan]:
    s = s or Settings()
    image = _snap8(image)
    world = World({"mode": "image-to-world", "prompt": prompt, "created": time.time()})
    with (stage("geometry:keyframe") if stage else _null()):
        v = image_to_world_view(world, image, models, s, prompt=prompt, fov_x=fov_x)
    sky_frac = float((~v.valid).mean())
    planner = ScenePlanner(models)
    with (stage("plan") if stage else _null()):
        plan = planner.plan_image(image, prompt, sky_frac=sky_frac, steps=expand_steps, seed=seed)
    if not plan.keyframe_prompt:
        # no prompt: describe the scene generically so the inpainter continues the style
        plan.keyframe_prompt = f"{'an indoor room interior' if plan.scene_type == 'interior' else 'an outdoor landscape'}, photorealistic, consistent style"
    world.meta.update({"scene_type": plan.scene_type, "plan": plan.to_dict(), "fov_x": v.camera.fov_x})
    log(f"[plan] scene={plan.scene_type} reasons={plan.reasons} fov_x={v.camera.fov_x:.1f}")
    if expand_steps > 0:
        if complete:
            complete_world(world, plan, models, s, max_steps=expand_steps, log=log, stage=stage)
        else:
            expand_world(world, plan, models, s, expand_steps, log=log, stage=stage)
    return world, plan


def text_to_world(prompt: str, models, s: Settings | None = None, expand_steps: int | None = None, seed: int = 0,
                  size: int = 512, log=print, stage=None, complete: bool = True) -> tuple[World, ScenePlan]:
    s = s or Settings()
    planner = ScenePlanner(models)
    plan = planner.plan_text(prompt, steps=expand_steps, seed=seed)
    log(f"[plan] scene={plan.scene_type} reasons={plan.reasons} steps={plan.expansion_steps}")
    with (stage("text2image:keyframe") if stage else _null()):
        key = models.get("text2image")(plan.keyframe_prompt, negative=s.negative_prompt, seed=seed, width=size, height=size)
    world = World({"mode": "text-to-world", "prompt": prompt, "created": time.time(), "scene_type": plan.scene_type,
                   "plan": plan.to_dict()})
    with (stage("geometry:keyframe") if stage else _null()):
        v = image_to_world_view(world, key, models, s, prompt=plan.keyframe_prompt, kind="generated")
    world.meta["fov_x"] = v.camera.fov_x
    log(f"[keyframe] fov_x={v.camera.fov_x:.1f} valid={v.valid.mean():.3f}")
    if plan.expansion_steps > 0:
        if complete:
            complete_world(world, plan, models, s, max_steps=plan.expansion_steps, log=log, stage=stage)
        else:
            expand_world(world, plan, models, s, plan.expansion_steps, log=log, stage=stage)
    return world, plan
