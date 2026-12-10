# Architecture

Orbis is a world-generation engine built so that **models are replaceable parts** and the
engine owns everything that makes a world consistent: the world representation, spatial
memory, planning, alignment, fusion, quality control, cost control and export.

```
                 ┌──────────────────────────── Engine (orchestrator.py) ───────────────────────────┐
 text / image /  │  plan ─► estimate cost ─► SpendGuard check ─► run stages ─► QC gate ─► export      │
 video / edits   │            (budget.py)        (fail-closed)    (pipelines/)  (qc/)     (export/)   │
                 └───────┬─────────────────────────────┬───────────────────────────────┬────────────┘
                         │ task requests               │ reads/writes                  │
                 ┌───────▼─────────┐          ┌────────▼──────────┐          ┌─────────▼──────────┐
                 │ ModelManager    │          │ World (world.py)  │          │ SpatialMemory      │
                 │ + Registry      │          │  views (RGB-D +   │◄────────►│ sparse voxel map:  │
                 │ license policy, │          │  camera), Gaussian│          │ occupied/free/     │
                 │ RAM budget, LRU │          │  cloud, mesh,     │          │ unknown, anchors,  │
                 └───────┬─────────┘          │  provenance       │          │ NBV, collisions    │
                         │                    └───────────────────┘          └────────────────────┘
      ┌──────────────────┼─────────────────────┬───────────────────┬──────────────────┐
  geometry           text2image            inpaint             segment             score
  MoGe-2 (MIT)       Dreamshaper-8 LCM     Dreamshaper-8-inp.  CLIPSeg (Apache)    SigLIP (Apache)
  DA-V2-S (Apache)   (OpenRAIL-M)          + LCM-LoRA          ...                 ...
  [GPU: MoGe-2-L,    [GPU: FLUX-schnell,   [GPU: FLUX-fill-    [SAM2, G-DINO]
   MapAnything]       Z-Image (Apache)]     class, Wan2.x]
```

## Design rules

1. **Pipelines ask for tasks, never for model names.** `models.get("geometry")` returns the
   highest-priority backend that the license policy allows and the hardware supports.
   Adding a stronger model means writing one adapter class and registering one
   `ModelCard` (`orbis/models/backends.py`). No pipeline changes.
2. **Licenses are data.** Every card carries `license`, `commercial`
   (`yes | conditional | revenue_cap | no | unknown`) and `conditions`. In `commercial`
   mode the registry refuses non-commercial weights. Every export's `manifest.json` lists
   the models that produced it, with their licenses and conditions.
3. **Spending is fail-closed.** Paid backends are never auto-selected. `SpendGuard`
   blocks any paid call unless *all* of these hold: `allow_paid`, a per-job cap, a
   per-month cap, a known price, and `ORBIS_SPEND_AUTHORIZATION=<job id>`. Charges are
   written to a JSONL ledger. A compute-time cap also applies to free local jobs.
4. **Geometry consistency is enforced by the engine, not hoped for from a model.** New
   content is generated only where the existing world is unseen (the render's
   disocclusion mask). Its depth is aligned to rendered depth with robust IRLS. The
   remaining log-depth residual is propagated into the new region with a harmonic
   (Laplace) solve, so new surfaces meet old ones without cracks. Then a seam-error gate
   accepts or rolls back the step.
5. **Everything measurable is measured.** Stage timings feed back into cost estimates
   (`.orbis/timings.json`). QC metrics are computed on renders, never estimated.

## Data model (`orbis/world.py`)

* `View`: camera (OpenCV K + c2w), RGB, z-depth (∞ = sky/invalid), validity mask, kind
  (`source | generated | captured | holdout`), prompt, metadata (alignment fit, seed …).
* `GaussianCloud`: means, scales, quaternions, opacity, RGB, plus `view_id`/`pix`
  back-links to the exact source pixel. Editing uses these links to lift 2-D masks to 3-D.
* `MeshData`: vertices, faces, vertex colours, `face_view` (texture-baking source) and
  `face_label` (sky vs scene).
* `World.meta["provenance"]`: append-only log of generation and edit events.

## Spatial memory (`orbis/memory/spatial_memory.py`)

A sparse voxel hash: occupancy counts and colours from surface points, plus free space from
carving camera rays (sky rays carve to the far range). Queries:

* `reveal_fraction(camera)`: ray-marches the map and reports `reveal` (rays that hit
  unknown space first, i.e. what generation would add) and `overlap` (rays that hit known
  surfaces, needed for alignment).
* `next_best_view(candidates, min_overlap)`: the planner's view selection.
* `check_path(cameras)`: camera-path collision detection.
* `anchors`: labelled 3-D boxes produced by text-prompted selection.

## Pipelines (`orbis/pipelines/`)

| Pipeline | Steps |
|---|---|
| text→world | plan (interior/exterior) → text→image keyframe → MoGe geometry → lift → N× expansion |
| image→world | geometry → lift → plan (lexicon + SigLIP + sky fraction) → optional expansion |
| expansion | NBV pick → mesh render → hole mask → inpaint → geometry at fixed FOV → robust align → harmonic seam fill → fuse new pixels only → seam gate (retry / rollback) |
| video→world | frames → pycolmap SfM → MoGe per frame at the SfM focal length → metric scale + per-frame alignment → multi-view consistency filter → TSDF mesh + Gaussians; hold-out frames for evaluation |
| edit | select by text (CLIPSeg per view → 3-D via back-links, outlier-filtered) or by box → remove / move / recolor / regenerate (remove + inpaint through the expansion machinery) / insert mesh |
| camera control | look-around / dolly / orbit paths (Catmull-Rom + slerp), collision check, MP4 fly-through |

## Rendering (`orbis/geometry/raster.py`)

Our own numba CPU renderers: a z-buffered triangle rasterizer, and an EWA 3D-Gaussian
splatting renderer (front-to-back alpha compositing, band-parallel). They are used for
hole masks, QC and previews. The original 3DGS rasterizer is non-commercial, and gsplat
(Apache-2.0) needs CUDA, so neither is required. gsplat is the planned GPU path for
splat *optimization*.

## Coordinate conventions

Internal: OpenCV cameras (x right, y down, z forward). World frame = first camera; metres
when the geometry backend is metric. Exports convert to Y-up, -Z forward, right-handed
(glTF / three.js / Godot). Unity's glTFast and Unreal's glTF importer convert to their own
frames.

## Extending

* **New model:** subclass-free adapter with `__call__`, then
  `REGISTRY.register(ModelCard(...), factory)`.
* **New paid provider:** implement `PaidProvider._request` (`orbis/models/paid.py`). It
  can only be reached through `SpendGuard.authorize`.
* **New pipeline stage:** a function taking `(world, models, settings)`. Wrap it in
  `engine.stage(name)` for timing and calibration.
