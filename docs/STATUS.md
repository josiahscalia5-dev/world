# Orbis: project status and handoff (single source of truth)

This file holds the progress log, the decisions, the measured results and the open work. It lets any new
session (this Claude account or another one) continue without the conversation history. **Update it
whenever something is completed, measured or decided.**

Last updated: 2026-12-10, session 6 on the owner's Windows laptop (branch `sync/pc-latest`, local only while the
GitHub repo is public). New since session 3: the engine service, the Orbis assistant and the splat-viewer export
(§5g); the live handoff is `docs/CHECKPOINT.md`. Earlier: end of session 3 (branch `claude/practical-tesla-d2761u`;
history restored from the session-2 bundle, branch `claude/spatial-ai-world-generation-vzge0o`). Session 3 ended
because the owner's credits on that account were running out.
- **Start with `docs/AI_HANDOFF_BRIEF.md`.** It says what was in progress and the next step.
- The website brief, with the owner's words, is in **`docs/WEBSITE_DESIGN_BRIEF.md`**.

---

## 0. Resume in a new session (read first)

### 0.1 Restore the code

**Easiest:** clone from GitHub. The repository is `josiahscalia5-dev/world`, branch
`claude/practical-tesla-d2761u`.

```bash
git clone https://github.com/josiahscalia5-dev/world && cd world && git checkout claude/practical-tesla-d2761u
```

**Offline (end of session 3):** use the handoff zip the owner downloaded, `orbis_handoff_session3.zip`. It holds:
- `orbis_repo.bundle`: the full git history;
- `source/`: a plain copy of the files;
- `chat-history/`: the session transcript, a readable copy and the owner's reference images.

Restore from it with:

```bash
git clone orbis_repo.bundle world && cd world && git checkout claude/practical-tesla-d2761u
```

**Older (sessions 1–2):** the handoff archive (`orbis_handoff.tar.gz`) contains the source tree and
`orbis_repo.bundle`, which holds the full git history.

```bash
tar xzf orbis_handoff.tar.gz            # gives orbis_handoff/
git clone orbis_handoff/orbis_repo.bundle world
cd world && git checkout claude/spatial-ai-world-generation-vzge0o
# Optional: publish it to GitHub yourself (from your own computer, with your own credentials):
git remote set-url origin https://github.com/josiahscalia5-dev/world.git
git push -u origin claude/spatial-ai-world-generation-vzge0o
```

**Since session 3 the code is on GitHub:** https://github.com/josiahscalia5-dev/world, branch
`claude/practical-tesla-d2761u` (the default and only branch; it contains the session-2 branch in its history).
`git clone https://github.com/josiahscalia5-dev/world && cd world && git checkout claude/practical-tesla-d2761u`.
The bundle in the handoff archive remains an offline alternative. (Sessions 2 and 3 first got HTTP 403 on push
until the owner connected GitHub at https://claude.ai/connect-github and installed the Claude GitHub App.)

### 0.2 Recreate the environment (CPU, free)

The environment is Python 3.13 on Linux. No GPU, no API keys or paid services are needed. Model weights download
from Hugging Face on first use, roughly 6 GB in total.

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
pip install -r requirements-lock.txt     # exact versions used; or: pip install -e .[dev]
# MoGe (MIT) without its GPU/gradio extras (already pinned in the lock file):
pip install --no-deps "git+https://github.com/microsoft/MoGe.git@74fbce054ebed49800de42d0ad0e83495065719a" \
  "utils3d_moge @ git+https://github.com/EasternJournalist/utils3d-moge.git@62f09d58509485564e24d5d9f6aac9ee9ebc0c37" \
  "pipeline @ git+https://github.com/EasternJournalist/pipeline.git@1c511390d90226c00c101f34b84df26a0f8789b4"
python -m pytest -q tests                # expect all tests to pass
```

### 0.3 Prompt to paste into the new Claude session

> Continue developing the Orbis spatial world-generation engine in this repo, branch
> `claude/practical-tesla-d2761u`. Read `docs/AI_HANDOFF_BRIEF.md` first, then `docs/STATUS.md` (all
> decisions, results and open tasks) and `docs/WEBSITE_DESIGN_BRIEF.md` (my website requirements, in my own
> words).
>
> Constraints:
> - Free and open-source resources only, CPU environment, no paid APIs or GPU rental.
> - Never call the World Labs, fal.ai or Tripo tools (they spend credits) without my explicit authorization.
> - Commercial licences only.
> - Be honest about what is tested, and label everything ✅/🧪/❌.
> - Don't restart or remove working features.
>
> Pick up where session 3 stopped: finish the two bright homepage concepts, show me desktop and mobile previews
> and wait for my approval. Then continue with section 6 "Open work" in priority order. Update docs/STATUS.md
> and commit and push after each milestone.

---

## 1. Goal and hard constraints

- **Goal:** an independent, commercially deployable spatial-intelligence agent and 3D world generator. It should
  match or exceed World Labs Marble/Atlas over time, measured with real benchmarks. It must not be an API
  wrapper.
- **Budget:** free and open-source only. No subscriptions, GPU rental or paid API calls without the owner's
  explicit authorization.
  - A World Labs Atlas MCP connector is attached to the cloud session. Its task tools spend credits. **None has
    ever been called.**
  - The engine's `SpendGuard` blocks every paid call unless all four are set: `allow_paid`, a per-job cap, a
    per-month cap, and `ORBIS_SPEND_AUTHORIZATION=<job_id>`.
- **Honesty:** no simulated results. Every number in this file comes from a real run in this repo, and the file
  says which runs produced it.
- **Licensing:** commercial use must be permitted. GPL/AGPL libraries are not linked: plyfile, pymeshfix and
  pymeshlab are avoided, and Blender may only run as a separate process. Non-commercial weights are excluded by
  the default `LicensePolicy`. See `docs/AUDIT.md`.

## 2. Hardware actually available

| Item | Value |
|---|---|
| CPU | 4-core Xeon with AVX-512 and AMX-BF16 |
| RAM | 15 GiB |
| GPU | none |
| Python | 3.13 |
| torch | 2.15 CPU build |

Network reaches PyPI, Hugging Face, the pytorch CPU index, npm and public git. Measured model speeds on this CPU:

| Model | Time | Settings |
|---|---|---|
| MoGe-2 ViT-S | 4.1–6.6 s per image | |
| Depth Anything V2 Small | 0.25 s | |
| Dreamshaper-8-LCM text-to-image | 8 s | 512², 4 steps, bf16 |
| Dreamshaper-8 inpaint + LCM-LoRA | 9.9 s | 512², 6 steps |

## 3. Architecture and key decisions (details in docs/ARCHITECTURE.md, docs/AUDIT.md)

1. **The engine owns the 3D state. Models are swappable plug-ins.**
   - `orbis/registry.py` holds a `ModelCard` per model: license, commercial flag, RAM, devices, priority, cost.
   - `LicensePolicy` selects the best permitted model for each task and device.
   - `ModelManager` keeps loaded models within a RAM budget (LRU).
   - A stronger GPU model is one registration. For example, `moge2-vitl` is already registered as CUDA-only.
2. **Geometry backbone:** MoGe-2 (MIT). It gives metric depth, intrinsics, normals and a sky/validity mask.
   - Why: it is the only commercially licensed monocular model that gives metric geometry together with the
     camera FOV.
   - Depth Anything V2-S (Apache) is the fallback.
3. **Generation:** Dreamshaper-8 LCM (OpenRAIL-M), plus the inpaint variant with LCM-LoRA, for CPU speed.
   - Matrix-3D and WorldGen were rejected as dependencies. They need FLUX.1-dev, which is non-commercial, and
     16–80 GB of VRAM.
   - HunyuanWorld was rejected because its license excludes the EU, UK and South Korea.
4. **World = posed views + fused Gaussians + fused mesh + spatial memory.**
   - Conventions: OpenCV cameras, world frame = first camera, metres.
   - Exports convert to Y-up.
5. **Expansion algorithm**, from `pipelines/core.py: expand_view`:
   1. Next-best-view is chosen from spatial memory.
   2. Render the mesh, then build a hole mask with a morphological open.
   3. Inpaint the dilated holes.
   4. Run MoGe at the fixed FOV.
   5. Robust IRLS scale fit on a ring around the holes: median init plus Cauchy weights.
   6. Harmonic (Laplace) fill of the log-depth residual, for seamless seams.
   7. Fuse only the new pixels: a discontinuity-cut mesh plus surface-aligned Gaussians.
   8. Seam-error gate at 0.15 relative error, with one retry, then rollback.
6. **Spatial memory** (`memory/spatial_memory.py`): a sparse voxel hash.
   - It stores occupied voxels and carves free space along camera rays.
   - It answers unknown/free/occupied queries, reveal/overlap ray-marching, next-best-view selection and
     collision checks.
   - Labeled anchors are used for edits. It is saved with the world.
7. **Renderers are our own numba CPU code**, so they need no CUDA and have no license issues:
   - z-buffer triangle rasterizer;
   - EWA Gaussian splatting with front-to-back alpha compositing.
8. **Video:**
   1. pycolmap SfM: PINHOLE camera, shared intrinsics, CPU.
   2. Per-frame MoGe with the SfM FOV.
   3. Global metric scale, then per-frame scale fit to the sparse points.
   4. Multi-view consistency filter.
   5. Numba TSDF and marching cubes, plus voxel-deduplicated Gaussians.
   6. Held-out frames are used for novel-view metrics.
9. **QC** (`qc/metrics.py`) measures: fidelity PSNR/SSIM, coverage from probe cameras, floater ratio, SigLIP text
   alignment, multi-view consistency and held-out PSNR. Configurable gates turn these into pass/fail.
10. **Exports:**
    - 3DGS PLY;
    - `.splat`;
    - textured GLB: repair → quadric decimation to 200k faces → xatlas UVs → texture baked from the source
      views, plus a 20k-face collider node;
    - Godot `.tscn`;
    - camera path JSON;
    - viewer HTML;
    - `manifest.json` with model licenses.
11. **Spend and compute control** (`budget.py`):
    - a cost and time estimate before every job (`TimingCalibration` learns from real stage timings);
    - a compute-minute cap;
    - a fail-closed `SpendGuard` with a JSONL ledger.

## 4. Implementation inventory

The ✅/🧪/❌ status of each feature is in section 7.

| Area | Files |
|---|---|
| Cameras, paths, quaternions | `orbis/camera.py` |
| Hardware detection | `orbis/hardware.py` |
| Model registry and license policy | `orbis/registry.py` |
| Budget, spend guard, timing | `orbis/budget.py` |
| Model backends and manager | `orbis/models/backends.py`, `orbis/models/manager.py`, `orbis/models/paid.py` (template only) |
| Rasterizer and splat renderer | `orbis/geometry/raster.py` |
| Gaussian cloud and PLY/.splat IO | `orbis/geometry/gaussians.py` |
| Back-projection and mesh from depth | `orbis/geometry/backproject.py` |
| Scale alignment, harmonic fill | `orbis/geometry/align.py` |
| Mesh repair and decimation | `orbis/geometry/mesh_ops.py` |
| TSDF fusion | `orbis/geometry/tsdf.py` |
| World container and IO | `orbis/world.py` |
| Spatial memory | `orbis/memory/spatial_memory.py` |
| Scene planner | `orbis/planner/scene_planner.py` |
| Core lift/expand | `orbis/pipelines/core.py` |
| Text/image-to-world, expansion loop | `orbis/pipelines/generate.py` |
| Video-to-world | `orbis/pipelines/video.py` |
| Editing | `orbis/pipelines/edit.py` |
| Camera control and video render | `orbis/pipelines/camera_control.py` |
| QC | `orbis/qc/metrics.py` |
| Export | `orbis/export/exporters.py` |
| Gallery renders | `orbis/viz.py` |
| Orchestrator, config, CLI | `orbis/orchestrator.py`, `orbis/config.py`, `orbis/cli.py` (`python -m orbis ...`) |
| Benchmarks | `benchmarks/synthetic.py`, `benchmarks/run_video_benchmark.py`, `benchmarks/run_image_edit_demo.py` |
| Tests | `tests/test_core.py` |

CLI commands:

```
python -m orbis models | hardware
python -m orbis text2world --prompt "..." --steps 10 --out runs/x [--dry-run]
python -m orbis image2world --image photo.jpg --steps 6 --out runs/y
python -m orbis video2world --video clip.mp4 --out runs/z
python -m orbis expand --world runs/x/world --steps 4
python -m orbis edit --world runs/x/world --select "chair" --op remove|move|recolor|regenerate
python -m orbis export --world runs/x/world --out runs/x/export
python -m orbis evaluate --world runs/x/world
python -m orbis render-path --world runs/x/world --kind look-around|dolly|orbit
```

## 5. Measured results (real runs on the CPU box)

### 5.1 Unit tests

13/13 pass. Two real bugs were found and fixed by them:
- the IRLS scale fit was biased by outliers;
- spatial-memory overlap missed the unknown shell in front of carved surfaces.

### 5.2 Image to world, single view (COCO living-room photo)

| Metric | Value |
|---|---|
| MoGe FOV | 77.6° |
| Mesh | 528k faces |
| Splat render | 0.34 s for 272k Gaussians |
| Source-view splat PSNR / SSIM | 27.8 / 0.855 |
| Novel-view coverage, mesh / splat | 0.65 / 0.68 |

Disocclusions are visible from the novel view.

### 5.3 Text to world, 10 steps: run `.runs/t2w_living`

- Prompt: "a cozy scandinavian living room with a sofa, wooden floor and large windows". Seed 7.
- This run predates the scale-fit fix in 5.1.
- **Timing:** estimate 5.1 min; text-to-image 12.1 s; geometry 6.3 s; each expansion step 16.5–20.3 s.
- **Accepted steps** (seam relative error), 9 in total:
  - yaw 0 pitch 26: .018
  - yaw −26: .021
  - yaw −52: .026
  - yaw −52 pitch 26: .022
  - yaw −78: .011
  - yaw −103: .027
  - yaw −129: .069
  - yaw −129 pitch 26: .054
  - yaw −129 pitch 52: .038
- **Rejected:** yaw −78 pitch 52 twice (seam .221 and .270), then rolled back. The quality gate works.
- **Result:** 1.55M Gaussians, 3.07M mesh faces, 10 views.
- **GLB:** 200k faces; texture coverage 0.634; 8.9 MB. Repair removed 14,947 stretched faces, 26 slivers and 12
  small components.
- **Gallery coverage** (`orbis/viz.py`; fraction of pixels with content, scene median distance 4.59 m):

| View | Coverage |
|---|---|
| Rotate yaw 0 / −60 / −120 | 0.999 / 0.998 / 0.996 |
| **Rotate yaw +60** | **0.0** (never generated: the planner only expanded toward negative yaw) |
| Pitch +30 | 0.911 |
| Pitch −35 (floor) | 0.271 |
| Walk forward 1.6 m | 0.972 |
| Step left 1.45 m | 0.826 |
| Step right and up 1.6 m | 0.967 |

- **Visual inspection:**
  - Rotations within the generated arc look coherent: windows, sofa, table and ceiling are consistent.
  - Translations show thin black disocclusion cracks behind objects, plus wall-edge slivers.
  - The bird's-eye view shows about a 150° arc of the room generated, not a closed room.

### 5.4 Video to world, synthetic ground-truth benchmark

Command: `benchmarks/run_video_benchmark.py`. Input: 24 frames at 480×360 of a procedural textured room, with
holdout every 6th frame. Output: `results/video_bench.json`.

| Metric | Value |
|---|---|
| Registered frames | 24/24 |
| Pose ATE RMSE (after Sim3) | **2.8 mm** |
| Metric scale error | **2.21×** (Sim3 scale; MoGe metric scale is wrong on this synthetic domain) |
| Depth AbsRel / δ1 (after alignment) | 0.057 / 0.9997 |
| Chamfer accuracy / completeness | 13.4 cm / 15.8 cm |
| F-score @5 cm / @10 cm | **0.136 / 0.318** (weak: per-frame monocular depth error dominates) |
| Held-out novel views, splat | PSNR 28.3, SSIM 0.857, coverage 0.998 |
| Held-out novel views, mesh | PSNR 25.3, SSIM 0.844, coverage 0.994 |
| Total time | 145 s (MoGe per frame 126 s, SfM 3.4 s, TSDF 1.1 s) |

### 5.5 Text to world, complete coverage, 40-step budget (session 3, code `1308c30`, before the seam patch)

Same prompt and seed as 5.3. This is the first real run of the session-2 complete-coverage planner (5b).

```bash
P="a cozy scandinavian living room with a sofa, wooden floor and large windows"
python -m orbis text2world "$P" --seed 7 --steps 40 --out .runs/t2w_living_complete
python -m orbis text2world "$P" --seed 7 --steps 10 --greedy --out .runs/t2w_living_greedy10   # fair "before"
python -I benchmarks/measure_world.py .runs/t2w_living_complete t2w_living_complete results
```

Results: `results/t2w_living_complete.json`, `results/t2w_living_greedy10.json` and their `_contact_sheet.jpg`.

| Metric | Greedy, 10 steps (same code) | Complete planner, 40-step budget |
|---|---|---|
| Wall time (estimate) | 6.6 min (5.5) | 28.9 min (15.8: the estimator does not count retries) |
| Views / steps used | 9 / 10 | 28 / 34 |
| Gaussians / mesh faces | 1.52M / 2.98M | 3.15M / 6.01M |
| Accepted views (of which soft) | 8 (0) | 27 (9) |
| Rejected attempts / all attempts | 4 / 12 | 41 / 68 |
| Completeness, 22 probes: mean / min | 0.354 / 0.0 | **0.982** / 0.848 |
| Solid coverage (layers excluded): mean / min | 0.351 / 0.0 | 0.970 / 0.622 |
| Rotation-only probes (18): mean / min | 0.323 / 0.0 | **0.990 / 0.980** |
| Walk probes at 1.62 m (4): mean | 0.491 | 0.944 |
| Gallery yaw +60 / yaw −120 / floor (pitch −35) | 0.278 / 0.122 / 0.271 | 0.999 / 0.996 / 1.0 |
| Source-view splat PSNR | 31.78 | 29.86 |
| Floater fraction | 0.00011 | 0.00018 |
| Seam relative error, max (gate ≤ 0.15) | 0.096 pass | **0.289 FAIL** |
| Overall QC gate | FAIL (coverage, completeness) | **FAIL** (consistency only) |
| SigLIP prompt prob. novel / keyframe; style vs keyframe | 0.134 / 0.593; 0.814 | 0.099 / 0.593; 0.811 |

The gallery's walk distances scale with the scene's median distance (4.6 m vs 1.68 m), so the gallery walk numbers
are not comparable between these runs. The completeness walk probes use a fixed 1.62 m and are.

- **Coverage is solved; consistency is not.** The world is closed: 360° rotations show content everywhere.
  The QC gate fails because 9 views were *soft-accepted* with seam errors up to 0.29.
- **Views that failed all 3 attempts** (seam error per attempt): ceiling yaw 0 pitch 38 (.53/.29/.41), ceiling yaw
  −45 pitch 38 (.29/.45/.50), **zenith** (.22/.28/.30), ring yaw −36 (.28/.28/.41), ring yaw −108 (5 % holes;
  .33/.31/.33), walk-in yaw 120 pitch −25 (.39/.27/.39), repair "move left 1.62 m" (.45/.31/.31). The repair loop
  later covered the zenith with a soft-accepted view (seam .28).
- **Visual inspection of the contact sheet (honest):**
  - yaw −60 and −120 show duplicated windows on tilted or misaligned planes;
  - the floor view (pitch −35) shows **windows painted below the floor**: the floor and ceiling prompts still
    contain "large windows";
  - the pitch +30 view has a beige slab at a wrong depth;
  - translated views show floating slabs and sheets;
  - the bird's-eye view shows an enclosed but irregular, layered room with cracks.
  - The greedy run is more coherent where it generated anything, but mostly black elsewhere.
- **Rollback bug, confirmed and measured.** ChatGPT's review (owner-supplied patch, §5d) predicted it.
  `drop_superseded_layers` deletes layer splats from the middle of the arrays, so truncating to the old length
  after a rejected attempt keeps that attempt's first splats and loses the deleted layer splats. In this world,
  **46,255 surface splats (1.51 %)** do not lie on the depth map of the view whose id they carry. They form
  contiguous blocks taken from the top image rows of rejected attempts. View ids are reused after a rollback, so
  each block was adopted by the next accepted view. 45k of them sit in views 24–27 (walk-in and repair).
  - The same number of background-layer splats was lost.
  - The mesh was restored correctly: the rollback restores the old mesh object.
  - The check is `orbis.qc.metrics.splat_provenance`.

## 5b. Work completed 2026-12-10 (session 2): unverified until a real run is reported in 5.5

- **Complete-coverage planner** (`pipelines/generate.py: complete_world`, `planner.coverage_schedule`).
  - Order: horizon ring, alternating left and right from the keyframe; floor ring and nadir; ceiling ring and
    zenith; walk-in views from free space; then a QC repair loop on the worst probe of the standard probe suite.
  - Candidates are scored by the exact empty-pixel fraction of a mesh render. Expansion views use at least a 70°
    FOV.
  - It is the default now; `--greedy` restores the old next-best-view loop.
- **Background layers** (`geometry/backproject.py: background_layer`, label 2).
  - The background surface continues up to 24 px behind every occluding edge (layered-depth idea), so small
    camera moves show no black cracks.
  - Layers count as *unknown* for planning, so real content is generated there. A layer is deleted once a
    generated view explains it (`drop_superseded_layers`).
  - The sky dome continues 24 px behind silhouettes.
- **Colour seam harmonization** (`pipelines/core.py: harmonize_colors`). The inpainter's colour/exposure drift,
  measured on the known ring, is spread over the generated region by a harmonic (Laplace) solve: a
  Poisson-style seamless blend.
- **Crack handling.**
  - Only holes at least about 5 px wide are generated. Thinner cracks are filled from context and fused.
  - This fixes the zebra artefacts that appeared where content was generated into combs of grazing-angle cracks.
- **Gate robustness.** Three attempts per coverage view. If the last attempt fails, it is soft-accepted when its
  seam error is ≤ 0.30, and reports flag it as `soft_accept`.
- **QC.** A `completeness` probe suite: 8 horizon yaws, 8 tilted views, 2 poles, plus walk probes in free space.
  It reports coverage and solid coverage (layers excluded). Gate: ≥ 0.95.
- **Oracle tests** (`tests/test_completion.py`). Exact renders of a synthetic room stand in for the models.
  - Coverage of the probe suite went from 0.14 to 0.984 in 38 steps (planner and fusion logic only; not
    generated content).
  - The tests also cover layers, harmonization and schedule balance. 18/18 tests pass.
- **Web preview.**
  - `orbis/export/viewer/index.html` is our own WebGL2 Gaussian splat renderer: instanced quads, worker
    counting sort, front-to-back blending.
  - A three.js GLB mode adds textured and wireframe views.
  - Controls: 6DoF fly with WASD/QE/ZC, mouse or touch, presets and a tour.
  - `orbis/export/web.py` writes 32-byte splat records and thins large worlds.
  - Verified in headless Chromium: splat and mesh modes agree in pose, and the output matches the CPU renderer.
- **Known artefact.** Unoptimized per-pixel surfels show striping on surfaces seen at very different angles than
  their source view. Thickening the normal axis did not help measurably. The fix is photometric optimization
  on GPU, or a frontal-view resolution upgrade (open work).

## 5c. Session 3 (2026-12-10, branch `claude/practical-tesla-d2761u`): in progress

- Restored the full history from `orbis_repo.bundle` (3 commits, head `1379bfd`). The tree matched the archive's
  `source/` copy exactly. `git push` first failed with HTTP 403 (§8); since the owner connected GitHub, every
  milestone is pushed to `claude/practical-tesla-d2761u`.
- Environment rebuilt from `requirements-lock.txt` with `uv pip install --no-deps` (the exact frozen set, torch
  `2.15.0+cpu`); see README. Tests before any change: 18/18.
- **SfM-anchored depth-correction field (§6.3): 🧪 benchmarked, does not help yet, now opt-in.**
  - `geometry/align.py: smooth_correction_field` fits a smooth field to the log ratio of SfM depth to scaled
    MoGe depth at a frame's sparse points: coarse node grid (16 px), bilinear data term, thin-plate bending plus
    a weak membrane regularizer, IRLS with Cauchy weights against bad tracks.
  - `pipelines/video.py: correct_depth_with_sparse` applies it after the per-frame scale fit.
  - **Video benchmark, same synthetic video** (`results/video_bench_field.json` vs `results/video_bench_nofield.json`):

    | Metric | Field off | Field on |
    |---|---|---|
    | Median abs log ratio at SfM points (fitted, not held out) | 0.0243 | 0.0039 |
    | Depth AbsRel / δ1 | 0.0524 / 0.9997 | **0.0446** / 0.9998 |
    | F-score @5 cm / @10 cm | 0.148 / 0.355 | 0.150 / 0.358 |
    | Chamfer accuracy / completeness | 12.7 / 14.8 cm | 13.4 / 14.9 cm |
    | Held-out splat PSNR / SSIM / coverage | **28.3 / 0.858 / 0.998** | 23.8 / 0.717 / 0.982 |
    | Gaussians | 156k | 119k |
    | Total time | 195 s | 158 s |

  - **Verdict: the field makes the world worse.** Depth error falls where SfM points exist, but each frame's field
    also extends its trend into areas with no points. Neighbouring frames then disagree there by more than 5 %,
    and the multi-view filter (≥ 1 neighbour within 5 %) drops those pixels: 24 % fewer Gaussians and −4.5 dB on
    held-out views.
  - `video_to_world(depth_field=False)` is now the default, pinned by a test; `--depth-field` enables it in the
    benchmark.
  - The F@10cm target of > 0.6 is far off with either setting. Next steps for the field:
    - decay to zero away from point support (a ridge term);
    - cross-frame consistency (one field per frame pair, or fit in 3D);
    - per-frame held-out acceptance.
  - The field-off baseline (F@10cm 0.355, chamfer 12.7/14.8 cm) differs from 5.4 (0.318, 13.4/15.8 cm), which
    was measured in session 1. The cause is unverified: possible causes are the session-2 code changes, the
    rebuilt environment, or non-determinism.
  - **Decision:** a soft-constrained thin-plate fit instead of a hard harmonic (Dirichlet) fill at the sparse
    pixels. Point constraints make a hard Laplace solution spiky in 2-D (log singularities). Cost if wrong: the
    field is a little smoother than exact interpolation at the points.
  - `tests/test_depth_correction.py`, 5 tests. A smooth 6.9 % shape error drops to ≤ 0.22 % despite 10 %
    outliers (test threshold 1 %); the field stays flat on correct depth; it generalizes to held-out points;
    too few points is a no-op; COLMAP pixel centres are handled and invalid pixels are untouched. The last test
    was mutation-checked: it fails with the correction disabled. Defaults (cell 16 px, smooth 1.0) come from a
    sweep on these synthetic tests.
- `README.md` written (§6.5 started).
- Tests: 23/23.

## 5d. Owner-supplied seam patch from ChatGPT's review: verification and real runs (session 3)

The owner supplied two patches from ChatGPT's offline review of the handoff:
- `orbis_seam_quality_fix1.patch`: code plus 9 tests;
- `orbis_status_update.patch`: a proposed version of this section.

ChatGPT reported 32 passing model-free tests and ran no real generation.

**Review and verification**
- Both patches apply cleanly at `1308c30`: `git apply --check` passes and the blob hashes in the patch headers
  match our tree.
- In our frozen environment: **32/32 tests** (23 existing plus 9 new), the count ChatGPT reported.
- Applied in `954a44c`:
  - a held-out 2-px seam band;
  - a robust log-depth field, tried only when scale-only alignment fails the hard gate;
  - the gate is evaluated **before** lifting and layer removal, so a rejected attempt never touches the world and
    the truncation rollback is gone;
  - soft accept only on the last attempt;
  - one revisit of failed or deferred sphere directions;
  - unresolved keys are persisted.
- Three follow-ups found in review, each with a test seen failing first (7 tests; 39/39 after):
  - **sky-only holes:** a hole bordered only by sky has no geometric seam, and the patch rejected such views
    forever. They are now accepted on the scale fit, flagged `seam_vacuous` and excluded from seam statistics.
  - **edit "regenerate":** it now uses the retry/soft-accept policy; with the patch it left a hole.
  - **field diagnostic:** field-corrected views report `field_hole_shift_p95`, how far the field's trend moves
    hole depth beyond the 2-px band that validated it. This diagnostic led to the root cause below.
- **The rollback leak the review predicted is real:** 46,255 surface splats (1.51 %) in the pre-patch world
  (§5.5). `qc.metrics.splat_provenance` measures it; both patched runs have 0.
- The status patch was not applied verbatim. Its "pending real validation" plan is carried out below with
  measured numbers.

**Real runs.** All three use the same prompt, seed 7, a 40-direction budget, the CPU and the same probe suite:
- A = pre-patch (§5.5, `1308c30`);
- B = patch plus follow-ups (`954a44c`);
- C = B plus surface-specific prompts and the orientation gate (`aafe8c1`).

Results: `results/t2w_living_{complete,patched,dirprompt}.json` and their contact sheets.

| Metric | A pre-patch | B patched | C + prompts + orientation gate |
|---|---|---|---|
| Wall time | 28.9 min | 20.4 min | 33.9 min ¹ |
| Views / Gaussians | 28 / 3.15M | 32 / 3.39M | 30 / 3.21M |
| Accepted views (soft) | 27 (9) | 31 (0) | 29 (0) |
| Rejected / all attempts | 41 / 68 | 1 / 32 | 33 / 62 |
| Directions that failed every attempt | 7 (zenith, 2 ceiling, 2 ring, walk-in, repair) | **0** | 6 (4 floor at pitch −38, 2 floor repairs) |
| Seam error median / max (gate ≤ 0.15) | – / 0.289 FAIL | 0.044 / 0.148 | 0.046 / 0.143 |
| Field used: attempts / accepted | – | 15 / 14 | 39 / 7 |
| Completeness mean / min ² | 0.982 / 0.848 | 0.989 / 0.958 | **0.991 / 0.958** |
| Solid coverage mean / min | 0.970 / 0.622 | 0.989 / 0.957 | 0.991 / 0.957 |
| Probes ≥ 0.99 | – | 10 | 15 |
| Rotation probes (18) mean / min | 0.990 / 0.980 | 0.990 / 0.958 | 0.992 / 0.958 |
| Walk probes at 1.62 m, mean | 0.944 | 0.981 | 0.984 |
| Source-view splat PSNR ³ | 29.86 | 26.36 | 27.73 |
| Floater fraction | 0.00018 | 0.00007 | 0.00021 |
| Provenance-inconsistent splats | 46,255 | **0** | **0** |
| Steep views below the orientation threshold | 8 / 15 | 14 / 16 | **0 / 13** |
| Floor / ceiling orientation, mean | 0.345 / 0.391 | 0.218 / 0.115 | 0.666 / 0.526 |
| QC gate | FAIL (consistency) | **PASS** | **PASS** |

¹ C made 62 attempts against B's 32. Some of C's attempts were also slowed by diagnostics running on the same
CPU. Its median attempt took 21.6 s (B: 22.7 s).
² A used 22 probes (4 walk probes); B and C have 20 (2 walk probes). The walk-probe count depends on the free
space found.
³ Not investigated why B and C are lower than A.

- The orientation score is the share of a steep view's new geometry that faces the way its surface should.
  It is reported by `qc.metrics.orientation_plausibility` (`aafe8c1`). Gate thresholds: floor 0.40,
  ceiling 0.25, poles 0.50. A's value was recomputed from its saved world.

**Visual inspection (honest)**
- **B:**
  - a floor view (view 11) has a window, curtains and a sofa painted into the floor; the floor prompt still said
    "large windows";
  - an upside-down sofa hangs on the ceiling;
  - zebra streaks where background splats show through cracks;
  - the keyframe looks framed by a beige wall.
- **C:** floors and ceilings no longer contain furniture or windows, so the surface prompts work. What remains:
  - the pitch +30 and −35 gallery views show a flat beige slab covering most of the frame, in front of the
    keyframe content (the "picture frame" below);
  - the step-left and step-right-up views show floating fragments and a sheet;
  - the bird's-eye view is enclosed but irregular, and floor is missing around the generation cameras (the 4
    failed floor directions).

**Root cause of tilted floors and ceilings (measured)**

Re-running MoGe on the stored images of B's accepted views shows that the raw predictions face the right way
but the fused geometry does not.

| View | Raw prediction | Fused |
|---|---|---|
| Floor 13 | 0.89 | 0.41 |
| Floor 14 | 0.64 | 0.14 |
| Floor 15 | 0.66 | 0.14 |
| Ceiling 22 | 0.35 | 0.03 |

- Horizontal views are unchanged.
- The score does not change with the normal stencil size (1–8 px), so this is geometry, not noise.
- **Cause:** the log-depth residual towards the existing geometry was continued across the whole hole (a
  harmonic fill with about 100 px decay). In field-corrected views the field's trend was too. So every new
  floor inherited the tilt of the existing floor it touched.
- C's gate rejected the same direction with nearly the same score on every seed (0.12 / 0.09 / 0.11,
  0.29 / 0.28 / 0.29, 0.22 three times, 0.03–0.05). The tilt is not in the generated content.

**Fix (`5a7617c`, 🧪: no real run has used it yet)**
- Hole depth = prediction × fitted scale × exp(screened residual).
- The residual fades as exp(−d/L), with L = `seam_blend_px` = 16 px.
- The field still decides the seam gate, but it no longer shapes new surfaces.
- Each accepted view reports `hole_bend_p95`.
- Tests: 2 new, both failing before the change.

**Offline evaluation on B's 31 views** (cached MoGe predictions):
- orientation = share of new geometry facing the expected way;
- step = median |log(new / nearest known)| for new pixels 1–3 px from known geometry;
- "Old" = the construction before the fix.

| View class | Old | Fill decay 50 px | 25 px | 12 px | Raw prediction (no blend) |
|---|---|---|---|---|---|
| Floor (7): orientation | 0.177 | 0.220 | 0.301 | 0.381 | 0.527 |
| Floor: step, max | 0.011 | 0.012 | 0.014 | 0.022 | 0.345 |
| Ceiling (7): orientation | 0.129 | 0.177 | 0.222 | 0.284 | 0.395 |
| Ceiling: step, max | 0.010 | 0.012 | 0.013 | 0.020 | 0.668 |
| Horizontal and walk (15): step, max | 0.022 | 0.022 | 0.022 | 0.030 | 0.326 |

- A shorter blend gives back the model's floor and ceiling shape while the seam step stays ≤ 0.03 (gate 0.15).
  With no blend at all, steps reach 0.67.
- **Exceptions:** the single nadir view gets worse (0.30 → 0.10; MoGe's own raw nadir prediction scores
  0.075). The zenith improves (0.14 → 0.41).
- **Caveat:** B's floor images contain painted windows (full prompt), so these scores understate what
  surface-prompted views give. The floor average at 12–25 px (0.30–0.38) is still below the 0.40 gate, so floor
  rejections may remain. **Run D measures this.**

**"Picture frame" (open).** The keyframe's FOV-widening step (view 1) puts its new border region at about
0.95–1 m, in front of keyframe content at 3–6 m.
- The seam band lies on the known side, so the gate cannot see a step between new and known content.
- Share of new pixels 3–6 px from known geometry that sit in front by more than 20 %:
  - view 1: 0.379;
  - view 2: 0.184;
  - all others: ≤ 0.061.
- A boundary step gate and a fix are open work (§6).

**Correction.** Commit `01e4b20` reported "61/61" tests; the suite had 60 tests, all passing.

## 5e. Video to world: ground-truth suite, baseline and frame preparation (session 3)

Plan: `docs/superpowers/plans/2026-12-10-video-v1-v2.md` (roadmap V1 and V2, `docs/VIDEO_ROADMAP.md`).

**Command.** `python -I benchmarks/run_video_suite.py --scenarios all --out results/<name>.json [--prep]`.
- Nine scenarios with exact cameras and depth (`benchmarks/video_scenarios.py`), all rendered from our own
  procedural rooms: 24 frames at 480×360; every 6th registered frame is held out of fusion.
- Metrics (`benchmarks/video_metrics.py`), after a Sim(3) fit of the estimated camera centres to ground truth:
  - registered frames and pose ATE;
  - depth AbsRel over the pixels each run keeps;
  - chamfer and F-score at 5/10 cm (mesh against the ground-truth surface seen by the fused frames);
  - held-out splat PSNR against the world's own frames.
- `holdout_ref_psnr`: held-out renders against the scene's **reference** frames (no HUD, flicker or blur),
  outside the HUD and moving-object masks, after one gain per colour channel. Comparable with and without
  frame preparation; the PSNR against the world's own frames is not, because preparation changes those frames.
- Leak counters:
  - `hud_gaussians`: splats lifted from a HUD pixel;
  - `ghost_gaussians`: splats inside the moving object's swept volume.
- A pipeline failure is recorded as `"status": "failed"` with its error. The JSON is rewritten after every
  scenario.

| Scenario | Stands in for |
|---|---|
| clean | hand-held video of a textured room |
| moving_object | a person or character walking through the shot (red box crossing the room) |
| hud | gameplay: letterbox bars, health bar, minimap, crosshair and text (21 % of the frame) |
| cel | cel-shaded animation: four flat shading bands per surface plus dark outlines |
| rotation | a tripod pan: 100° of rotation in place, no parallax |
| cut | an edited video: hard cut to a different room at frame 12 |
| lowtex | weakly textured walls (6 % contrast) |
| exposure | auto-exposure flicker: gain 1 ± 0.25 per frame |
| blur_dup | hand-held motion blur on every third frame and a 4-frame pause |

**Baseline: today's pipeline before V2** (code `06ffd65`, `results/video_suite_baseline.json`):

| Scenario | Status | Registered | ATE | AbsRel | F@10cm | Held-out PSNR | Leaks | Time |
|---|---|---|---|---|---|---|---|---|
| clean | ok | 24/24 | 2.7 mm | 0.050 | 0.385 | 28.41 | – | 172 s |
| moving_object | ok | 24/24 | 6.3 mm | 0.063 | 0.419 | 20.75 | **5,724 ghost splats** | 149 s |
| hud | ok | 24/24 | 10.7 mm | 0.270 | 0.070 | 14.36 | **8,116 HUD splats** (of 110k) | 193 s |
| cel | ok | **2/24** | 64 mm | 0.562 | 0.000 | – | – | 23 s |
| rotation | failed | – | – | – | – | – | crash (`ValueError` in matmul) | 60 s |
| cut | failed | – | – | – | – | – | crash (`ValueError` in matmul) | 43 s |
| lowtex | failed | – | – | – | – | – | "SfM failed: no reconstruction" | 2 s |
| exposure | ok | 24/24 | 3.6 mm | 0.057 | 0.320 | **17.65** | – | 178 s |
| blur_dup | ok | 24/24 | 4.2 mm | 0.075 | 0.365 | 26.54 | – | 284 s |

**Run-to-run noise** (clean, same code, three runs; COLMAP is not deterministic):
- F@10cm 0.385 / 0.310 / 0.328;
- held-out PSNR 28.41 / 28.27 / 28.34;
- AbsRel 0.050 / 0.058 / 0.055.

Differences smaller than these spreads are not results. The replicates ran next to other jobs, so their
times (263 s, 231 s) are not comparable.

**What the baseline shows:**
- **cel is silently degraded.** COLMAP registered 2 of 24 frames, and the run still reported "ok" with a
  two-frame world. A minimum-registration check belongs to robust tracking (V3).
- **rotation and cut crashed** with a matrix-shape error. COLMAP had returned a model with registered frames
  but 0 3D points. Fixed in `6a64318` (`pick_sfm_model`): such a model is refused with "SfM failed: the largest
  model registered N frames but kept only M 3D points …". Tracking without parallax is V3 work.
- **lowtex** fails in SfM (V3).
- **moving_object** bakes the moving box into the room as 5,724 ghost splats (V4).
- **hud** lifts 8,116 splats from HUD pixels into the room; geometry accuracy collapses (F@10 0.07).
- **exposure** flicker costs 10.8 dB of held-out PSNR against clean.

**V2 frame preparation against none** (end of session 3).

What preparation does:
- picks keyframes, dropping blurred, paused and duplicate frames and splitting at cuts;
- masks static overlays and letterbox bars out of SfM and fusion;
- divides out per-frame exposure after SfM.

Data:
- full-suite runs: `results/video_suite_prep.json` and `results/video_suite_noprep.json`;
- replicates of exposure and blur_dup: `results/video_suite_rep_{prep,noprep}_*.json`, run after `41d9a24`, which
  keeps blurred frames as geometry-only frames when the frame budget has room.
- "Ref PSNR" is `holdout_ref_psnr`, the comparable held-out metric described above.

| Scenario | Registered (prep / none) | ATE mm | AbsRel | F@10cm | Ref PSNR | Leaks |
|---|---|---|---|---|---|---|
| clean | 24 / 24 | 2.9 / 2.9 | 0.056 / 0.055 | 0.321 / 0.335 | 28.22 / 28.28 | – |
| moving_object | 24 / 24 | 6.3 / 6.4 | 0.064 / 0.063 | 0.401 / 0.414 | 21.57 / 21.61 | ghost splats 5,731 / 5,673 |
| hud | 24 / 24 | **5.0 / 16.2** | **0.145 / 0.378** | **0.107 / 0.042** | **23.01 / 17.20** | HUD splats **0 / 6,426** |
| exposure | 24 / 24 | 3.6 / 3.6 | 0.061 / 0.052 | 0.266 / 0.379 | **28.26 / 20.85** | – |
| blur_dup | 14 / 24 (prep run before `41d9a24`) | 3.3 / 4.2 | 0.075 / 0.076 | 0.230 / 0.364 | **27.65 / 22.44** | – |
| cel | failed / failed | – | – | – | – | refused: 2 frames, 31 points |
| rotation | failed / failed | – | – | – | – | refused: 3–4 frames, 0–2 points |
| cut | failed / "ok" | – / 21.7 | – / 0.234 | – / 0.018 | – / 22.71 | prep: "no reconstruction"; none: 12 frames, unusable geometry |
| lowtex | failed / failed | – | – | – | – | "no reconstruction" |

**Replicates.** These lists include the full-suite runs.

| Scenario | Prep: F@10cm | Prep: Ref PSNR | None: F@10cm | None: Ref PSNR |
|---|---|---|---|---|
| exposure | 0.266 / 0.345 / 0.306 | 28.26 / 28.26 / 28.16 | 0.379 / 0.264 | 20.85 / 20.83 |
| blur_dup, after `41d9a24` (20 frames registered with prep) | 0.283 / 0.432 / 0.289 | 27.31 / 27.79 / 27.33 | 0.364 / 0.366 / 0.427 | 22.44 / 24.48 / 24.77 |

**What it shows:**
- Held-out reference PSNR rises by about 7.4 dB on exposure, 3–5 dB on blur_dup and 5.8 dB on hud. clean and
  moving_object are unchanged within the run-to-run noise.
- The overlay mask removes every HUD splat (6,426 → 0) and cuts HUD pose error from 16.2 to 5.0 mm.
  - HUD geometry is still far below clean (F@10 0.107 against about 0.33): the depth model still sees the bars and
    HUD.
  - Follow-up: fill overlay pixels before depth.
- F@10 spreads overlap on exposure (0.27–0.35 with prep, 0.26–0.38 without).
  - blur_dup may be slightly lower with prep (0.28–0.43 against 0.36–0.43). Three runs cannot separate it.
- cut fails cleanly with prep. Without prep it reported "ok" with an unusable 12-frame world. Reconstructing each
  segment and keeping the best is V3.
- **Ruling: frame preparation is on by default.** `python -m orbis video2world` runs it; `--no-prep` turns it
  off.

**Final review of the V1/V2 plan.** This was a self-review (no subagent reviewer).

Fixed test-first:
- the blur_dup reference at paused frames;
- after a cut, the reconstructed segment now gets the whole frame budget;
- a loading-side test for `load_frames`.

Rulings:
- cel, rotation, lowtex and cut need robust tracking (V3): four of nine scenarios make no world until then.
- Moving-object ghosts are unchanged; separating moving objects is V4.
- HUD geometry is below clean; the follow-up is above.
- The suite gives keyframe selection the scenario's 24 frames, with no 4× candidate pool. It measures dropping
  bad frames, not choosing among candidates.

Deferred minors:
- Production QC holdout PSNR also scores HUD and letterbox pixels.
- F-score ground truth comes from the fused frames only.
- `video_prep.rejected` reports the whole-video analysis, not the per-segment one after a cut.
- A capped segment's leftover budget is not passed on.
- An empty frame folder raises IndexError instead of a clear message.

Bookkeeping left: the plan ledger (`.superpowers/`, git-ignored) has no completion lines for Tasks 3 and 7.
All seven tasks are implemented and committed (`06ffd65` … `41d9a24`).

## 5f. Website: homepage design concepts (session 3)

Full brief, the owner's words, the state of the files and the next steps: **`docs/WEBSITE_DESIGN_BRIEF.md`**.

**Round 1** (`design/homepage-concepts/round-1/`): two dark concepts.
- They used the real living-room world for the imagery.
- They were published as a private preview artifact, "Orbis homepage concepts"
  (`e3a13ab6-b776-4ae8-9d56-c07b3ba0cddb`).
- The owner's round-2 message ruled out dark, brown and gray backgrounds, so round 1 is set aside.

**Round 2** (in progress at the end of session 3):
- `concept-1.html`, "Daylight studio": a Grok-like app shell with a sidebar, cobalt accents and Albert Sans type.
- `concept-2.html`, "Golden hour": a sunset sky with floating world orbs, Fraunces and Figtree type, and a
  sunshine Generate button.
- The markup, CSS and JavaScript are written. The image data arrays are still empty, and neither concept has been
  screenshotted yet.
- Images: 40 real first views from the text-to-world keyframe step (`design/homepage-concepts/gallery/`, about
  7 s each on CPU), with the bright ones chosen.
- Nothing on the live product has changed. No implementation happens before the owner approves a concept.

## 6. Open work, in priority order

0. **Website: paused by the owner (2026-12-10, about 18:00).**
   - The owner builds the homepage and workspace designs in Emergent.sh. They will be connected to the engine
     through the engine service (`docs/API.md`). Do no design work until the owner asks.
   - Integration checklist for those pages:
     - run `python -m orbis serve`;
     - allow the pages' origin with `--cors-origin`;
     - use uploads, jobs and polling, the world library, the `viewer_urls` iframes and `/assistant`.
   - Rounds 2 to 4 (concept pages) stay in `design/` for reference.
1. **Run D:** a real text-to-world run with the new hole-depth construction (`5a7617c`). Use the same prompt
   and seed as runs A, B and C, and compare floor/ceiling orientation, failed directions and the gate (§5d).
   - If floors still fail the 0.40 orientation gate, choose `seam_blend_px` from the offline evaluation (it now
     includes an 8 px variant).
   - Never lower the gate.
2. **"Picture frame" fix:**
   - add a boundary front-step gate (new content in front of known content at the seam), developed test-first;
   - replay the keyframe FOV-widening step (yaw 0, attempt seed 1007) to test fixes.
3. **Video to world as a flagship feature:** `docs/VIDEO_ROADMAP.md`, milestones V1–V11.
   - V1 benchmark suite: ✅ done (§5e).
   - V2 frame preparation (keyframes, overlay/HUD masks, exposure): ✅ done and on by default (§5e).
     - Leftover: fill overlay pixels before depth (HUD geometry).
     - Leftover: the deferred minors in §5e.
   - Next is **V3, robust tracking**: cel, rotation, cut and lowtex make no world today.
     - Tracker fallback.
     - Per-segment reconstruction after cuts.
     - A minimum-registration check.
   - Then: moving-object separation, reconstructed-vs-generated provenance, completion of
     unseen areas, game-ready export (collision, navmesh, LOD, mobile), scene decomposition, the five modes,
     viewer walk/fly, natural-language edits.
4. **Interactive preview:**
   - the own WebGL2 splat viewer is now written by every service export (`web` format) and served at
     `viewer_urls.splats` (§5g);
   - still to do: publish it as an artifact, and walk mode with collision in the viewer (navmesh from the collider);
   - send the GLB, PLY and .splat files.
4b. **Engine service, next steps (§5g):**
   - a push channel for progress (server-sent events);
   - a language-model planner behind `Assistant.plan()` (a local model, or a paid API only with the owner's
     authorization);
   - accounts and storage when the product is hosted;
   - multi-image and panorama inputs as new job types.
5. **Run the edit demo** (`benchmarks/run_image_edit_demo.py`) and an exterior text-to-world run.
6. **Docs:** BENCHMARKS and EVALUATION (the Marble/Atlas comparison is in `docs/PARITY.md`).
7. **GPU tier** (needs the owner's approval to rent any GPU; nothing is rented):
   - MoGe-2-L;
   - gsplat optimization of splats against the source views;
   - a permissive panorama/video world model;
   - MapAnything (Apache-2.0) or π³ (BSD-2) multi-view geometry;
   - an LLM scene planner;
   - Infinigen (BSD) synthetic data to fine-tune custom weights.

## 7. Capability status (honest)

✅ = working and tested here · 🧪 = implemented but experimental or only partly tested · ❌ = not implemented

| Capability | Status | Notes |
|---|---|---|
| Text → 3D world (interior) | ✅ | complete 360° coverage (completeness 0.99), QC gate passes in runs B and C (§5d); visual artefacts remain (picture-frame slab, floating fragments) |
| Image → 3D world | ✅ | single view plus expansion |
| Video → 3D world | 🧪 | synthetic ground truth only (9-scenario suite, §5e); geometry accuracy weak (clean F@10cm 0.31–0.39); 4 of 9 scenarios (cel, rotation, cut, lowtex) make no world yet (V3); flagship plan in `docs/VIDEO_ROADMAP.md` |
| Video frame preparation (keyframes, HUD/letterbox masks, exposure) | ✅ | on by default; measured on the suite: HUD splats 6,426 → 0, held-out PSNR +7.4 dB with exposure flicker (§5e) |
| Video modes: gameplay, animation, game-ready, editable scene | ❌ | planned as presets on the video pipeline (VIDEO_ROADMAP V9) |
| Exterior worlds | 🧪 | sky dome and planner path exist; no end-to-end exterior run yet |
| World expansion with quality gate | ✅ | gate runs before fusion, so a rejected attempt leaves the world untouched; 0 provenance-inconsistent splats in runs B and C |
| Surface-specific prompts for floor/ceiling views | ✅ | run C: no furniture or windows painted into floors |
| Orientation gate for steep views | ✅ | run C: 0/13 accepted steep views below threshold; it also exposed the tilt bug below |
| Hole depth keeps the geometry model's shape | 🧪 | `5a7617c`; unit-tested and evaluated offline on run B's views; no real run yet (run D) |
| Spatial memory (persistent, saved with world) | ✅ | unit-tested; used for NBV and collision |
| Editing (remove/move/recolor/regenerate) | 🧪 | implemented; demo not run yet |
| Gaussian splats (fused, unoptimized) | ✅ | no photometric optimization (GPU tier) |
| Textured mesh GLB with collider | ✅ | 8.9 MB GLB produced and baked |
| Godot scene export | 🧪 | written by runs B and C (`godot_scene`); not yet opened in Godot |
| Web viewer (own WebGL2 splats + three.js GLB) | 🧪 | verified in headless Chromium (§5b); not yet published as an artifact |
| 360° panorama export (2560×1280) | ✅ | coverage 0.9999 on run B (`results/t2w_living_patched_panorama.jpg`) |
| Camera paths and MP4 render | 🧪 | implemented; walkthrough render pending |
| QC metrics and gates | ✅ | coverage gate failed a 1-step world, correctly; splat provenance and orientation metrics added |
| Cost estimate, spend guard | ✅ | fail-closed unit test |
| Engine service: HTTP API, job queue, world library | ✅ | `orbis/service/`, `python -m orbis serve`, `docs/API.md`. Pieces: uploads, persistent jobs in worker processes, cancel, restart recovery, copy-on-write library, Range downloads, OpenAPI, CORS, private-network preflight, token with signed file paths. Tested in `tests/test_service.py` (10 tests, real worker processes) plus the real photo-to-world run in §5g |
| Orbis assistant (plain English → engine jobs) | 🧪 | the rule-based planner understands the documented command families; it confirms long jobs and remembers per-session context. `tests/test_assistant.py` (5). There is no language model yet |
| Lighting estimation + lit GLB (`orbis/lighting/`, Claude Duet) | 🧪 | 11 synthetic tests; on the real bakery world (single view, 6% panorama coverage) it ran in 3.6 s but labelled a weak bright spot `sun` (key_to_ambient 0.007): needs a coverage/energy rule (docs/COORDINATION.md finding 1) |
| Navigation grid: floor, clearance, regions, spawn, A* (`orbis/navigation/`, Claude Duet) | ✅ | 9 synthetic tests; on the real bakery world: 3 s on 549k faces, up vector right, 8.4 m² walkable, spawn found; viewer walk mode not wired yet |
| World bundles `.orbisworld` save/load (`orbis/bundle/`, Claude Duet) | ✅ | 7 tests; real bakery world: 64.8 MB, pack 3 s, unpack 1 s, reload byte-identical; save/restore through the engine service API (§5h) |
| Duet's job service (`orbis/jobservice/`, renamed at integration) | 🧪 | 21 tests with a fake engine; the owner decides whether it stays next to `orbis/service/` (docs/COORDINATION.md) |
| Paid provider adapter | ❌ | template only, disabled |
| Splat optimization (3DGS training) | ❌ | needs GPU (gsplat, Apache-2.0) |
| LLM planner | ❌ | keyword plus SigLIP planner only |
| Custom model weights | ❌ | plan in roadmap |
| Public website (homepage, dashboard) | ❌ | the owner is designing it in Emergent.sh (2026-12-10); it will drive the engine through the engine service. Older concept mock-ups: §5f |

## 8. Failed commands and resolutions log

| When | Command or step | Failure | Resolution |
|---|---|---|---|
| backends | MoGe `infer` on CPU | "Input type Half and bias float" | `use_fp16=False` on CPU |
| backends | `load_lora_weights` | needs PEFT | `pip install peft` (Apache) |
| backends | SigLIP tokenizer | needs SentencePiece | `pip install sentencepiece protobuf` |
| scratch | run script outside the package | `ModuleNotFoundError: orbis` | `PYTHONPATH=/home/user/world` |
| t2w | planner stopped after 1 step | fixed 45° yaw candidates had no overlap with a 47° FOV | FOV-relative `fov_grid` candidates |
| tests | scale fit gave 1.66 instead of 2.5 | IRLS started from least squares, biased by outliers | median init plus Cauchy weights |
| tests | memory overlap 0 | unknown shell in front of carved surface | 4-cell look-ahead in `reveal_fraction` |
| export | GLB bake | `cv2.remap` asserts on more than 32767 sample rows | own numpy bilinear sampler |
| export | Godot `.tscn` missing | key check `"glb" in files`; actual key is `textured_mesh_glb` | fixed |
| shell | `sleep N; ...` | blocked by harness | background runs with until-loops |
| git | `git push` | HTTP 403: Claude GitHub App lacks repo access | owner must connect GitHub or install the App; meanwhile the git bundle is in the handoff archive |
| session 3 | `git push -u origin claude/practical-tesla-d2761u` | HTTP 403 again: "Claude doesn't have GitHub access to josiahscalia5-dev/world" | **resolved:** the owner connected GitHub and installed the App; the push succeeded (`28fef02`) |
| session 3 | bare `pytest` | `import file mismatch`: test modules in git-ignored `deliverables/handoff_staging/` shadowed ours | `testpaths = ["tests"]` in `pyproject.toml` |
| session 3 | run C timing | diagnostics on the same 4-core CPU slowed some attempts to 99–118 s | quality is unaffected (fixed seeds); heavy runs now go one at a time |
| session 3 | gallery script `from orbis.planner import ScenePlanner` | ImportError | `from orbis.planner.scene_planner import ScenePlanner` |
| session 3 | headless Chromium plays the hero video | no H.264 in Playwright's Chromium | ship a WebM source next to the MP4 |
| session 3 | committing design videos | `*.mp4` is git-ignored | WebM and poster files are committed; MP4s are rebuilt by `design/homepage-concepts/round-1/tools/make_assets.py` |
| session 3 | Computer Use to watch the owner's browser | no computer-use tools in this cloud session, and no machine attached | the owner sent screenshots instead |
