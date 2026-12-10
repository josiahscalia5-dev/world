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
                   seed: int = 0, log=print, stage=None, fov_x: float | None = None) -> tuple[World, ScenePlan]:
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
        expand_world(world, plan, models, s, expand_steps, log=log, stage=stage)
    return world, plan


def text_to_world(prompt: str, models, s: Settings | None = None, expand_steps: int | None = None, seed: int = 0,
                  size: int = 512, log=print, stage=None) -> tuple[World, ScenePlan]:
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
        expand_world(world, plan, models, s, plan.expansion_steps, log=log, stage=stage)
    return world, plan
