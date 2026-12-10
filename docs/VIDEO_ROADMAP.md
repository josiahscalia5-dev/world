# Video → 3D world: audit, gaps and roadmap

Started 2026-12-10 (session 3). The owner wants video-to-3D-world to be a flagship feature: real-world,
gameplay, animated, cinematic and reference videos become detailed, explorable, editable 3D worlds that
developers, designers, game creators and ordinary users can take into their own projects. Preserve the
look of the video; don't redesign the place. Mark clearly what was reconstructed and what was generated.

Labels: ✅ working and tested here · 🧪 implemented, experimental or partly tested · ❌ not implemented.
Every ✅ in this file links to a test or a measured result.

## 1. Audit: what exists today

The pipeline is `orbis/pipelines/video.py: video_to_world`, run by `python -m orbis video2world <video|frame dir>`.

| Stage | Today | Status | Evidence |
|---|---|---|---|
| Frame extraction | `load_frames`: frames sampled uniformly from a video or frame folder, resized to ≤ 640 px; with preparation, 4× `max_frames` candidates for keyframe selection | ✅ | every benchmark run; `test_load_frames_samples_candidates_and_keeps_short_videos_whole` |
| Keyframe selection | `video_prep.select_keyframes` (V2): blurred frames, pauses and cuts detected; keyframes spread evenly over the camera motion; after a cut the largest segment is reconstructed with the whole budget; blurred frames that only fill an unused budget give depth but no colour | ✅ | 13 tests; suite: exactly the 6 blurred and 4 paused frames rejected, the cut found (STATUS §5e) |
| Camera tracking | pycolmap SIFT + exhaustive (≤ 40 frames) or sequential matching, one PINHOLE camera, incremental mapping; overlay masks keep features off the HUD; the largest model with ≥ 2 frames and ≥ 50 points wins, else a clear error; **no fallback tracker** | ✅ textured video; ❌ rotation, flat-shaded, low-texture, cut segments | suite: 24/24 on clean, hud, exposure, moving_object; cel, rotation, lowtex and cut fail (STATUS §5e) |
| Depth | MoGe-2 ViT-S per frame with the SfM focal length; global metric scale from MoGe/SfM; per-frame scale fit to the sparse points | ✅ | AbsRel 0.052, δ1 0.9997 on the synthetic room |
| SfM-anchored correction field | `depth_field=True` | 🧪 opt-in | benchmark: worse held-out PSNR (28.3 → 23.8 dB) (STATUS 5c) |
| Multi-view consistency | a pixel survives if ≥ 1 of ±2 neighbouring frames agrees within 5 % | ✅ | |
| Fusion | TSDF (≤ 192 voxels per axis) → marching cubes → mesh repair; pixel-aligned Gaussians (stride 2) with voxel de-duplication | ✅ | F@10 cm 0.355, chamfer 12.7/14.8 cm, 156k Gaussians, 195 s |
| Held-out evaluation | every 6th frame excluded from fusion; splat PSNR/SSIM/coverage on held-out frames | ✅ | held-out PSNR 28.3 dB, SSIM 0.858 |
| Spatial memory | voxel occupancy + colour, saved with the world | ✅ | unit tests |
| Moving objects | none: people/cars/characters are fused as static geometry and corrupt SfM | ❌ | |
| Game HUD / letterbox / overlays | `video_prep.overlay_mask` (V2): static pixels with crisp fixed edges or touching the letterbox; masked out of SfM and of every fused pixel | ✅ | 8 tests; suite hud: 8,116 → 0 splats from HUD pixels, ATE 10.7 → 5.0 mm (STATUS §5e) |
| Exposure / white-balance drift | `video_prep.exposure_gains` (V2): per-frame colour gains from SfM tracks (alternating medians, clipped samples dropped), divided out before depth and fusion | ✅ | 5 unit tests; suite exposure: gains 0.748–1.250 recovered (true 0.75–1.25), held-out PSNR 17.65 → 28.33 dB (STATUS §5e) |
| Completion of unseen areas | the generic `expand` command can run on a saved world, but no video-aware planner and **no test on a captured world** | ❌ | |
| Reconstructed vs generated labels | views carry `kind` (captured / holdout / generated) and every splat its `view_id`, but exports and viewer do not expose it | ❌ | |
| Defect detection | QC: floaters, coverage, held-out fidelity; mesh repair removes small components and slivers | 🧪 | |
| Separate editable objects | edit ops select by CLIPSeg text mask or box, then remove/move/recolor/regenerate | 🧪 | demo not run |
| Exports | PLY, .splat, GLB (texture bake + 20k-face collider), Godot `.tscn`, web viewer, 2560×1280 panorama | ✅ PLY/splat/GLB/panorama; 🧪 Godot, viewer | `tests/test_panorama.py`; GLB 200k faces baked |
| Navigation mesh, LODs, mobile tier, per-object nodes | none | ❌ | |
| Viewer | Spark-based `viewer.html` (orbit + W/S) and an own WebGL2 viewer with tours; no walk mode with collision | 🧪 | |
| Modes | one generic `video2world` | ❌ gameplay / animation / game-ready / editable-scene | |

**Benchmarks:** the V1 suite (`benchmarks/run_video_suite.py`, STATUS §5e) runs nine ground-truth scenarios rendered by our
own code: clean, moving object, HUD + letterbox, cel-shaded, pure rotation, scene cut, low texture, exposure flicker, blur and
pauses. Still missing: real video with ground truth (TUM RGB-D, CC BY 4.0, not yet attempted), exteriors, water, mirrors.

## 2. Gaps against the owner's requirements

| Requirement | Gap | Feasible on this CPU box? |
|---|---|---|
| Modes: video / gameplay / animation → world, game-ready environment, editable scene | one generic mode | yes: modes are presets on one pipeline (preprocessing, tracking, export package) |
| Interiors, exteriors, buildings, tunnels, landscapes, curved structures | only one synthetic box room tested | measure on new scenarios and real video |
| Colours, textures, materials, lighting | no exposure normalization; texture bake picks one frame per face | yes: exposure gains from SfM tracks, seam-aware texture blending |
| Dimensions, proportions, spatial relations | metric scale from MoGe (scale error measured) | yes: report scale error on real video with GT |
| Reflections, water, vegetation | monocular depth is wrong on mirrors and water; splats are diffuse (no view dependence) | partly: detect and mask unstable regions; view-dependent splats need the GPU optimizer |
| Automatic frame extraction, intelligent keyframes | uniform sampling | yes: sharpness, parallax (optical flow), cut detection, duplicates |
| Camera motion tracking | SfM only, aborts on failure | yes: masks into SfM, a flow + depth PnP fallback tracker, segment splitting at cuts |
| Moving character / object separation | none | yes (first version): motion-residual + multi-view inconsistency + CLIPSeg "person/car" masks; SAM 2.1 (Apache-2.0) as the precise upgrade |
| Multi-view geometry | per-frame depth + consistency filter + TSDF | CPU: better fusion; GPU tier (owner approval): MapAnything (Apache-2.0) or π³ (BSD-2) |
| Persistent spatial memory | exists | extend with object anchors and provenance |
| Texture and colour consistency | none | yes |
| Completion of unseen areas | none for video | yes: reuse the gated expansion (inpaint + depth + seam/orientation gates) from trajectory-near cameras |
| Reconstructed vs generated, clearly distinguished | not exposed | yes: per-splat/per-face provenance in PLY, GLB node split, viewer toggle, QC share |
| Defect detection and repair | partial | yes: hole probes, floaters, slivers, small-hole filling |
| Walk / fly exploration | orbit + W/S only | yes: walk mode with gravity and collision against the collider/navmesh, fly mode |
| Select / move / remove / replace objects | text-mask edits only | yes (first version): geometric decomposition into planes + object clusters, per-object ops |
| Colours, textures, lighting, materials edits | recolor only | partly: tint, brightness, simple relight of baked colours |
| Expand environments | generic expand | covered by completion above |
| Natural-language edits | `--select <noun> --op <verb>` only | yes: a rule-based instruction parser; local LLM (Qwen2.5 1.5B, Apache-2.0) optional |
| Unity / Unreal / Blender / Godot exports | GLB (all four import glTF) + Godot scene | yes: game package with LODs, collision, navmesh, named nodes, per-engine notes; Unity/Unreal cannot be run here, so those stay 🧪 until an owner test |
| Textured meshes, splats, separate objects, collision, navigation, mobile | textured mesh, splats, collider only | yes: navmesh, LODs, mobile budgets, object nodes |

## 3. Constraints

- **Hardware:** 4-core CPU, 15 GiB RAM, no GPU. No GPU, paid API or credits without the owner's explicit
  authorization for that specific action (`orbis/budget.py` SpendGuard stays fail-closed).
- **Licenses:** commercially usable only (AUDIT.md). DUSt3R/MASt3R, VGGT-1B (non-commercial) and Inria 3DGS are excluded.
- **Gameplay footage:** Orbis reconstructs whatever the user uploads; worlds made from third-party games may carry
  that game's IP. The docs will say so. Our tests use only our own synthetic footage.
- **Honesty:** quality gates are never loosened to report success; every claim cites a test or a benchmark number.

## 4. Approaches considered

1. **Improve the existing SfM + monocular-depth pipeline, CPU-first, behind a pluggable geometry backend** (chosen).
   Keeps everything that works and is testable now; each improvement is measured on ground-truth scenarios. Its quality
   ceiling is per-frame depth plus fusion without photometric optimization; the backend interface lets the GPU tier
   replace exactly that stage later.
2. **Switch to a multi-view foundation model** (MapAnything Apache-2.0, π³ BSD-2). The best geometry, but GPU-bound
   (1B+ parameters): untestable here without spending, and it would replace rather than improve the pipeline.
   Kept as the GPU tier behind the backend interface.
3. **Generate the world with a video world model** (camera-controlled video diffusion). Redesigns the place instead of
   preserving it, which the owner ruled out for reconstruction; useful only for completing unseen areas, and GPU-bound.

## 5. Roadmap

Each milestone ends with tests, a benchmark run, a STATUS.md entry and a pushed commit.

| # | Milestone | Done when |
|---|---|---|
| V1 | **Benchmark suite with ground truth.** Synthetic scenarios from our own procedural scenes: clean room, moving object, game HUD + letterbox, cel-shaded "animation", pure rotation, scene cut, low texture. Real video with ground truth: TUM RGB-D (CC BY 4.0) if reachable. Metrics: registered frames, pose ATE, scale error, depth AbsRel, F@5/10 cm, held-out PSNR/SSIM, dynamic/HUD mask IoU, ghost splats on moving objects. | one command runs every scenario and writes `results/video_suite.json`; baseline recorded for today's pipeline |
| V2 | **Intelligent frame processing.** Keyframe selection (sharpness, parallax from optical flow, cut detection, near-duplicates), static-overlay (HUD) and letterbox masks, per-frame exposure normalization. | unit tests on synthetic sequences; suite shows no regression on clean and gains on HUD/blur scenarios |
| V3 | **Robust tracking.** Masks into SfM; a fallback tracker (optical flow + depth PnP) when SfM fails or registers too few frames; split at cuts into segments. | pure-rotation, low-texture and cut scenarios produce worlds instead of aborting; ATE reported |
| V4 | **Moving-object separation.** Motion residual after camera compensation + multi-view inconsistency + text masks (CLIPSeg); excluded from static fusion and SfM; kept as labelled dynamic objects. | mask IoU and ghost-splat count on the moving-object scenario |
| V5 | **Provenance.** Per-splat and per-face source (reconstructed / generated); PLY attribute, GLB node split, viewer toggle, QC share of generated content. | tests; exported files carry the labels |
| V6 | **Completion of unseen areas** for captured worlds with the gated expansion, labelled generated. | completeness probes before/after on a captured world; seams and orientation within gates |
| V7 | **Game-ready export.** LODs, collision, navigation mesh (walkable surfaces with slope, clearance and step limits), mobile tier (splat and texture budgets), named nodes, Godot scene with collision + NavigationRegion3D, Unity/Unreal/Blender notes. | tests on the synthetic room (floor walkable, boxes not); GLB opens in Blender (separate process) if installable |
| V8 | **Scene decomposition** into editable objects: planes (floor, walls, ceiling) and object clusters, labelled with CLIPSeg/SigLIP; per-object select/move/remove/replace. | tests on the synthetic room with known boxes |
| V9 | **Modes** as presets: `video2world`, `gameplay2world`, `animation2world`, `video2game`, `video2scene`. | CLI + tests; suite runs each preset on its scenario |
| V10 | **Viewer:** walk (gravity + collision) and fly modes, provenance toggle; published as an artifact. | manual check + headless screenshot |
| V11 | **Natural-language edits:** instruction parser over the edit ops. | tests |
| GPU | Needs owner approval: MapAnything / π³ geometry backend, gsplat photometric optimization (view-dependent appearance), SAM 2.1 video masks, video-diffusion completion. | not started; nothing rented |

## 6. Progress log

Entries are added here and in STATUS.md as milestones land.
