# Orbis: handoff brief for ChatGPT or any other AI assistant

Give this file to the assistant together with `orbis_handoff.zip`, which holds the source code, the full git
history, `docs/STATUS.md` and `CHAT_HISTORY.md` (what was asked and done in the latest session). The brief stands
alone. `docs/STATUS.md` holds the detailed log and the measured numbers, and it is the single source of truth.

The code is also on GitHub: https://github.com/josiahscalia5-dev/world, branch `claude/practical-tesla-d2761u`
(the repository's default and only branch; the repository is currently **public**).

---

## 1. What you are helping with

**Orbis** is an independent spatial-intelligence world generator. It turns text, a single image or a video into
a persistent, explorable 3D world that is stored as Gaussian splats, a textured mesh and a spatial memory. The
long-term quality target is World Labs **Marble** and **Atlas**, measured by benchmarks rather than claimed.

It is *not* an API wrapper. The engine owns:
- the 3D state, the planner, the spatial memory and the fusion;
- quality control and repair;
- the renderers and the exports.

Pretrained open models are swappable plug-ins chosen through a license-aware registry.

## 2. Non-negotiable rules from the owner

1. **No spending.** No subscriptions, paid APIs, GPU rental or credits without the owner's explicit
   authorization for that specific action.
   - The code enforces this with a fail-closed `SpendGuard` (`orbis/budget.py`). Do not weaken it.
2. **Commercially usable licenses only.**
   - Allowed: MIT, Apache-2.0, BSD, OpenRAIL-M (pass its use restrictions on).
   - Not allowed: FLUX.1-dev, original Inria 3DGS code, HunyuanWorld (region exclusions), or any other
     non-commercial weights or code.
   - Do not link GPL/AGPL libraries: no plyfile, pymeshfix or pymeshlab. Blender may only run as a separate
     process.
   - Check every new dependency, and record it in `docs/AUDIT.md`.
3. **Honesty.**
   - Never present simulated, invented or unverified results as real.
   - Label every capability ✅ working and tested, 🧪 experimental or partly tested, or ❌ not implemented.
   - If you cannot run something, say so and do not guess the numbers.
4. **Preserve progress.** Do not restart or rewrite from scratch; extend the modular architecture.
5. **Persist everything.** After each milestone, update `docs/STATUS.md` (decisions, implementations, results,
   failures, open work) and commit.

## 3. Architecture in one page

```
orbis/
  registry.py        ModelCard (license, commercial flag, RAM, device, cost) + LicensePolicy selection
  budget.py          cost/time estimate, TimingCalibration, fail-closed SpendGuard + ledger
  models/            backends: MoGe-2 (metric depth+FOV+normals, MIT), Depth-Anything-V2-S (Apache),
                     Dreamshaper-8 LCM text2image + inpaint (OpenRAIL-M), CLIPSeg, SigLIP (Apache)
  geometry/          numba CPU renderers (mesh z-buffer, EWA Gaussian splatting), depth->mesh with
                     discontinuity cuts, background layers, Gaussians from RGB-D, robust scale fit,
                     harmonic (Laplace) seam fill, TSDF, mesh repair/decimation
  memory/            SpatialMemory: sparse voxel hash (occupied/free/unknown), ray carving,
                     next-best-view, collision checks, labelled anchors - saved with the world
  planner/           scene type (interior/exterior), full-sphere coverage schedule, walk-in positions
  pipelines/         core (lift/expand), generate (text/image->world, complete_world), video (SfM+TSDF),
                     edit (select/remove/move/recolor/regenerate), camera_control (paths, MP4)
  qc/                fidelity, coverage, completeness probe suite, floaters, SigLIP alignment, gates
  export/            3DGS PLY, .splat, textured GLB (xatlas+bake, collider), Godot .tscn, cameras, manifest
  orchestrator.py    Engine: estimate -> spend guard -> pipeline -> save -> QC gate -> export -> report
  cli.py             python -m orbis text2world|image2world|video2world|expand|edit|export|evaluate|render-path
```

**Conventions:**
- OpenCV cameras: x right, y down, z forward.
- The world frame is the first camera. Units are metres.
- Exports convert to Y-up glTF.
- Gaussian/face labels: -1 = surface, 1 = sky dome, 2 = hidden background layer.

**World expansion loop** (`pipelines/core.py: expand_view`):
1. Render the mesh from the new camera to find holes.
2. Inpaint the holes.
3. Harmonize colors with a Poisson-style seam fix.
4. Run monocular metric geometry at the fixed FOV.
5. Robust scale fit on the known ring around the holes.
6. Harmonic fill of the log-depth residual, so seams meet the existing geometry.
7. Fuse only the new pixels.
8. Seam-error quality gate, then retry or roll back.

`complete_world` orders the views as follows:
1. Horizon ring, alternating left and right.
2. Floor ring and nadir.
3. Ceiling ring and zenith.
4. Walk-in views from free space.
5. A QC repair loop on the worst probe camera.

## 4. Where things stand

See `docs/STATUS.md` §5 for the exact numbers.

**Working on CPU** (4-core Xeon, 15 GB RAM, no GPU):
- text→world and image→world with expansion, quality gates and rollback;
- spatial memory;
- exports: GLB, PLY and `.splat`;
- QC metrics;
- unit tests and oracle integration tests.

**Experimental:**
- **Video→world:** SfM pose error is 2.8 mm on the synthetic benchmark, but monocular depth limits geometry
  accuracy (F@10cm 0.32).
- **Editing:** implemented; the demo has not been run.
- **Exteriors:** the code path exists but has not been run end to end.

**Missing:**
- Splat photometric optimization. It needs a GPU (gsplat, Apache-2.0).
- An LLM planner.
- Custom fine-tuned weights.

**Session 3 (2026-12-10), details in `docs/STATUS.md` §5c and later:**
- The history was restored from the session-2 bundle and pushed to GitHub (the 403 is fixed).
- The environment was rebuilt from the lock file; tests went from 18/18 to 23/23.
- 🧪 **Video depth correction field** (`geometry/align.py: smooth_correction_field`,
  `pipelines/video.py: correct_depth_with_sparse`): fits a smooth log-depth correction to each frame's SfM
  points. It is unit-tested; the video benchmark re-run that measures its effect on F@10cm was still pending
  when this brief was written.
- A real 40-step complete-coverage text→world run (same prompt and seed as STATUS §5.3) and a greedy 10-step
  re-run with current code were running for the before/after coverage comparison. Their numbers go into
  STATUS once measured; if STATUS has no such section yet, the runs did not finish.
- `README.md` was added.

## 5. Highest-value next tasks

1. **Coverage and continuity:** full-sphere coverage, walk-in disocclusion fill, background layers, color seam
   harmonization. Verify on real runs with the probe-suite completeness metric; the target is ≥ 0.95.
2. **Video geometry:**
   - an SfM-anchored smooth depth-correction field (implemented and unit-tested in session 3; measure it with
     the benchmark, with and without `--no-depth-field`), and multi-view depth consistency;
   - a real-video test;
   - target F@10cm > 0.6 on `benchmarks/run_video_benchmark.py`.
3. **Splat quality:**
   - a CPU-feasible photometric refinement of colors and opacities on small worlds;
   - the GPU path: gsplat optimization against all views; this needs the owner's approval for any GPU.
4. **Stronger permissive models** as registry entries, behind the same interfaces:
   - MoGe-2-L;
   - MapAnything or another permissive multi-view geometry model;
   - a permissive panorama or video world model, after a license audit.
5. **LLM planner** (local, Apache-2.0 weights): richer scene layouts and object lists.
6. **Custom weights:** fine-tune the geometry and inpaint adapters on Infinigen (BSD) synthetic rooms, with the
   synthetic benchmark as the regression test.

## 6. How to work with the code in ChatGPT

- Upload `orbis_handoff.zip`. ChatGPT's file tool can unzip it and read and edit files.
- ChatGPT's sandbox normally **cannot download** the model weights (about 6 GB from Hugging Face) or install
  torch, so it **cannot run the generation pipeline**. Use ChatGPT for:
  - code review;
  - design;
  - writing new modules and tests;
  - documents.
- Run real jobs and tests where Python has internet access:
  - a Claude Code cloud session on the GitHub repo `josiahscalia5-dev/world` (branch
    `claude/practical-tesla-d2761u`; it contains the earlier branch `claude/spatial-ai-world-generation-vzge0o`
    in its history);
  - or the owner's own computer.
  - Setup is in `docs/STATUS.md` §0.2.
- Return changes as unified diffs or complete files, so they can be applied and tested elsewhere.

## 7. Paste-ready opening prompt for ChatGPT

> I'm attaching `orbis_handoff.zip` and `AI_HANDOFF_BRIEF.md` for my project **Orbis**. It is an independent
> text/image/video-to-3D-world engine. The long-term target is World Labs Marble/Atlas quality.
>
> Please read `AI_HANDOFF_BRIEF.md` and then `docs/STATUS.md` inside the zip before answering. Follow the
> rules in section 2 of the brief:
> - no spending of any kind;
> - commercial-license-only models and libraries;
> - never present untested results as real;
> - preserve the existing architecture instead of restarting;
> - label everything ✅/🧪/❌.
>
> Your sandbox probably cannot download the models, so don't try to run the generation pipeline. Help me
> with design, code review and new code as unified diffs that I will run elsewhere.
>
> First task: <describe the task, e.g. "review `orbis/pipelines/video.py` and design the SfM-anchored
> depth-correction field from STATUS.md §6.3, then write the code and a unit test">.
>
> At the end, tell me exactly what to update in `docs/STATUS.md`.
