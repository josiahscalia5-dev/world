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


def _used_view_keys(world: World) -> set:
    """Release failed-only keys persisted by older schedulers, but keep resolved ones."""
    used = set(world.meta.get("used_view_keys", []))
    failed, resolved = set(), set()
    for rec in world.meta.get("expansion", []):
        key = rec.get("view_key")
        if key is None:
            continue
        if rec.get("accepted") or rec.get("skipped") or rec.get("note") == "nothing to reveal":
            resolved.add(key)
        else:
            failed.add(key)
    return used - (failed - resolved)


def expand_world(world: World, plan: ScenePlan, models, s: Settings, steps: int, retries: int = 1,
                 log=print, stage=None) -> list[dict]:
    """Planner-driven expansion: pick the next-best view from spatial memory, inpaint+fuse,
    gate on seam quality before fusion; on failure, retry with a new seed, then try another view."""
    planner = ScenePlanner(models)
    base = world.views[0].camera
    used = _used_view_keys(world)
    attempted = set(used)
    records = []
    for step in range(steps):
        key, cam, table = planner.next_view(plan, world.memory, base, attempted)
        if cam is None:
            log(f"[expand] step {step}: no candidate with enough overlap remains; stopping")
            break
        attempted.add(key)
        hint = planner.direction_hint(key, plan.scene_type)
        reveal = next((t["reveal"] for t in table if t["key"] == key), None)
        first = len(records)
        resolved = _attempt(world, key, cam, plan.keyframe_prompt or plan.prompt, hint, models, s,
                            plan.seed + 1000 * (step + 1), retries, records, log, stage, allow_soft=False)
        for rec in records[first:]:
            rec.update(step=step, reveal_pred=reveal)
        if resolved:
            used.add(key)
    world.meta["used_view_keys"] = sorted(used)
    world.meta.setdefault("expansion", []).extend(records)
    return records


def _attempt(world: World, key: str, cam, prompt: str, hint: str, models, s: Settings, seed0: int, retries: int,
             records: list, log, stage, phase: str = "", min_hole_frac: float = 0.01,
             allow_soft: bool = True, orient: tuple | None = None) -> bool:
    """Retry rejected predictions; expand_view commits only a gated candidate."""
    for attempt in range(retries + 1):
        seed = seed0 + attempt
        with (stage(f"expand:{key}") if stage else _null()):
            r = expand_view(world, cam, prompt, models, s, seed=seed, hint=hint, min_hole_frac=min_hole_frac,
                            allow_soft=allow_soft and attempt == retries, orient=orient)
        rec = {"phase": phase, "view_key": key, "attempt": attempt, "seed": seed, "hole_frac": round(r.hole_frac, 4),
               "seam_rel_err": round(r.seam_rel_err, 4), "accepted": r.accepted, "seconds": round(r.seconds, 1),
               "note": r.note, "skipped": r.skipped, "soft_accept": r.soft_accept,
               "seam_vacuous": bool(r.align.get("seam_vacuous")), "align": r.align}
        rec.update({k: r.align[k] for k in ("color_seam_before", "color_seam_after") if k in r.align})
        records.append(rec)
        verdict = "SKIP" if r.skipped else "SOFT ACCEPT" if r.soft_accept else "ACCEPT" if r.accepted else "REJECT"
        log(f"[{phase or 'expand'}] {key} attempt {attempt}: hole={r.hole_frac:.3f} seam_err={r.seam_rel_err:.3f} "
            f"{verdict} ({r.seconds:.1f}s) {r.note}")
        if r.skipped or r.accepted:
            return True
        # A no-overlap/invalid-depth failure has no View either, but unlike a skip
        # it is retryable. No rollback is necessary because the world is unchanged.
    log(f"[{phase or 'expand'}] {key}: all attempts rejected by the seam quality gate")
    return False


def _orientation(scene_type: str, pitch: float, up: np.ndarray, s: Settings, min_pitch: float = 30.0):
    """(expected normal, minimum share) for a steep view, or None: floor/ground geometry must face
    up and ceiling geometry down; the poles look straight at the surface and need more of it.
    Exterior views looking up see sky, which has no geometry to check."""
    if abs(pitch) < min_pitch or (scene_type != "interior" and pitch > 0):
        return None
    if scene_type != "interior":
        key = "ground"
    else:
        key = "pole" if abs(pitch) >= 60 else ("floor" if pitch < 0 else "ceiling")
    return (up if pitch < 0 else -up), s.orient_min[key]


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
    used = _used_view_keys(world)
    attempted = set(used)
    records: list[dict] = []
    steps = 0

    up = -base.c2w[:3, 1]  # world up: the text-to-world keyframe camera is level (OpenCV y points down)
    src_prompt = plan.prompt or plan.keyframe_prompt
    prompts_used = world.meta.setdefault("expansion_prompts", {})

    def run(phase, key, cam, hint, seed0):
        nonlocal steps
        # steep views (floor/ceiling rings, poles, steep repair probes) get a surface-specific prompt
        pitch = float(np.degrees(np.arcsin(np.clip(float(cam.forward @ up), -1.0, 1.0))))
        dp = ScenePlanner.direction_prompt(src_prompt, plan.scene_type, pitch) if src_prompt else None
        if dp:
            surface = ("floor" if pitch < 0 else "ceiling") if plan.scene_type == "interior" else ("ground" if pitch < 0 else "sky")
            prompts_used.setdefault(surface, dp)
        ok = _attempt(world, key, cam, dp or prompt, "" if dp else hint, models, s, seed0, retries, records, log, stage,
                      phase, orient=_orientation(plan.scene_type, pitch, up, s))
        steps += 1
        attempted.add(key)
        if ok:
            used.add(key)
        return ok

    # phase 1: sphere coverage from the origin --------------------------------------------
    queue = list(ScenePlanner.coverage_schedule(plan.scene_type, ecam.fov_x, ecam.fov_y))
    deferred = []

    def sphere_candidate(item, revisit=False):
        phase, key, yaw, pitch = item
        if key in used:
            return
        cam = ecam.with_pose(base.c2w @ yaw_pitch_pose([0, 0, 0], yaw, pitch))
        h = hole_fraction(world, cam, solid_only=True)
        if h < min_hole:
            log(f"[{phase}] {key}: already covered (holes {h:.3f}) - skipped")
            used.add(key)
            attempted.add(key)
            return
        if h > max_hole:
            if not revisit:
                deferred.append((item, len(world.views)))
            log(f"[{phase}] {key}: insufficient context (holes {h:.3f}) - deferred")
            return
        ok = run(phase, key, cam, ScenePlanner.direction_hint(key, plan.scene_type), plan.seed + 1000 * (steps + 1))
        if not ok and not revisit:
            deferred.append((item, len(world.views)))

    for item in queue:
        if steps >= max_steps:
            break
        sphere_candidate(item)

    # At most one revisit per failed/deferred direction, and only after another view
    # was committed. Re-render to check context; do not force high-hole views through
    # the gate. Leave room for the requested walk/repair phases when possible.
    for item, view_count in deferred:
        if steps >= max(0, max_steps - walk_steps - repair_steps):
            break
        if len(world.views) > view_count:
            sphere_candidate(item, revisit=True)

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
                    if key in attempted:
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
        probes = [(n, c) for n, c in probe_suite(world) if f"repair:{n}" not in attempted]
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
    world.meta["completion"] = {"steps": steps, "fov_expand": round(fov, 2),
                                "unresolved_sphere_keys": [key for _, key, _, _ in queue if key not in used]}
    return records


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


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
