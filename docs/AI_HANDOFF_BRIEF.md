# Orbis: handoff brief for a new Claude Code session (or any other AI assistant)

Read this first. Then read:
- `docs/STATUS.md`, the single source of truth: decisions, measured numbers, open work, capability table;
- `docs/WEBSITE_DESIGN_BRIEF.md` if the task touches the website.

Last updated: 2026-12-10, end of session 3. The session ended because the owner's credits on that Claude account
were running out. The owner continues on another account.

**Where the code is:**
- GitHub: https://github.com/josiahscalia5-dev/world, branch **`claude/practical-tesla-d2761u`**. It is the only
  branch and contains all earlier work. The repository is **public**: never commit chat transcripts, personal data
  or screenshots of other companies' websites.
- Offline copy: `orbis_handoff_session3.zip`, which the owner downloaded from the chat. It holds:
  - the git bundle;
  - a plain source copy;
  - the chat history: the full transcript, a readable version and the owner's reference images;
  - `START_HERE.md`.

---

## 0. Start here (new session checklist)

1. Get the code: `git clone https://github.com/josiahscalia5-dev/world && cd world && git checkout
   claude/practical-tesla-d2761u`.
   - Or, from the zip: `git clone orbis_repo.bundle world`.
   - For new work, keep using this branch, or a branch named by your session. Ask the owner before creating
     `main`.
2. Environment, only needed to run the engine (CPU only, free): `docs/STATUS.md` §0.2.
   - That is Python 3.13, a venv, CPU torch, `requirements-lock.txt` and MoGe at pinned commits.
   - The model weights (about 6 GB) download from Hugging Face on first use.
   - The website concepts need no Python: they are static HTML.
3. Run the tests: `python -m pytest -q tests` (all should pass; 60+ tests).
4. Continue with **§3 "What to do next"** below, in order.

## 1. What Orbis is

Orbis is an independent spatial-intelligence world generator. It turns **text, a single image or a video** into
a persistent, explorable 3D world, stored as:
- Gaussian splats;
- a textured mesh;
- a spatial memory.

Exports:

| Export | Status |
|---|---|
| GLB with collider | ✅ |
| PLY | ✅ |
| .splat | ✅ |
| 360° panorama | ✅ |
| Godot .tscn | 🧪 |
| Web viewer | 🧪 |

The long-term quality target is World Labs **Marble** and **Atlas**, measured by benchmarks rather than claimed
(`docs/PARITY.md`).

In the owner's words, the goal is "my own powerful, independent AI system that matches or exceeds the features,
capabilities and generation quality of World Labs Marble and Atlas … genuine, fully explorable, editable and
exportable 3D environments, not simplified demonstrations."

It is *not* an API wrapper. The engine owns:
- the 3D state, the planner, the spatial memory and the fusion;
- quality control and repair;
- the renderers and the exports.

Pretrained open models are swappable plug-ins, chosen through a license-aware registry.

## 2. Non-negotiable rules from the owner

1. **No spending.** No subscriptions, paid APIs, GPU rental or credits without the owner's explicit
   authorization for that specific action.
   - The code enforces this with a fail-closed `SpendGuard` (`orbis/budget.py`). Do not weaken it.
   - **Never call the World Labs Atlas/Marble, fal.ai or Tripo tools or connectors.** They spend credits; only
     the owner can authorize them. Reading public docs is fine.
2. **Commercially usable licenses only.**
   - Allowed: MIT, Apache-2.0, BSD, OpenRAIL-M (pass its use restrictions on), and OFL for fonts.
   - Not allowed: FLUX.1-dev, the original Inria 3DGS code, HunyuanWorld, DUSt3R/MASt3R, VGGT-1B, or any other
     non-commercial weights or code.
   - Do not link GPL/AGPL libraries: no plyfile, pymeshfix or pymeshlab. Blender may only run as a separate
     process.
   - Record every new dependency in `docs/AUDIT.md`.
3. **Honesty.**
   - Never present simulated, invented or unverified results as real.
   - Label every capability ✅ working and tested, 🧪 experimental or partly tested, or ❌ not implemented.
   - If you cannot run something, say so and do not guess numbers.
   - On the website: no invented customer numbers, reviews, partners or generation results; mock-ups clearly
     marked as mock-ups.
4. **Preserve progress.** Do not restart, rewrite from scratch, remove working features or lower quality gates.
   Extend the modular architecture.
5. **Persist everything.** After each milestone, update `docs/STATUS.md` (decisions, results, failures, open
   work), then commit and push.
6. **Website process:** two concepts → real desktop and mobile previews → the owner approves one → dashboard
   preview → implement only after authorization.

## 3. What to do next (in this order)

### 3.1 Finish homepage round 2

This was in progress at the cutoff; it is the owner's latest request.

Everything is in `docs/WEBSITE_DESIGN_BRIEF.md`. In short:
- Two bright concepts exist as HTML files: `design/homepage-concepts/concept-1.html` ("Daylight studio", a Grok
  Imagine-like app shell) and `concept-2.html` ("Golden hour", a sky with world orbs).
- Their image data arrays are **empty**; the brief's §4.3 gives the data shapes the code expects.
- The real images to use are in `design/homepage-concepts/gallery/views/`: 40 first views from Orbis's own
  text-to-world keyframe step. The brief's §4.4 says which are bright enough and how to label them.
- Steps:
  1. Crop the images into `design/homepage-concepts/media/`.
  2. Fill the arrays.
  3. Screenshot both concepts at 1440, 1280, 820 and 390 px wide (`design/tools/shoot.js`; change its font check
     to Albert Sans, Fraunces and Figtree).
  4. Fix what looks wrong.
  5. Write the chooser `index.html`.
  6. Republish the private preview artifact (slug `e3a13ab6-b776-4ae8-9d56-c07b3ba0cddb`, `mode: "replace"`).
  7. Show the owner desktop and mobile previews of both, and ask them to pick one.
- **Do not implement the final site before the owner approves.** After approval, make a dashboard preview in the
  same identity (reference: image 5, the Dovetail dashboard).
- The owner's reference images are not in the public repo. They are in the handoff zip
  (`chat-history/user-attachments/`). If you don't have them, the brief describes them in words.

### 3.2 Text to world: choose `seam_blend_px`, then run D

See STATUS §5d and §6.1.
- Command: `python -m orbis text2world "a cozy scandinavian living room with a sofa, wooden floor and large
  windows" --out .runs/t2w_living_construct --steps 40 --seed 7`. It takes about 25–35 min on 4 CPU cores.
- Measure with `python -I benchmarks/measure_world.py .runs/t2w_living_construct t2w_living_construct results`.
- Compare floor and ceiling orientation against runs B and C. Never lower the 0.40 orientation gate.

### 3.3 The "picture frame" fix

Add a boundary front-step gate, test-first (STATUS §6.2).

### 3.4 Video V3: robust tracking

cel, rotation, cut and lowtex make no world today (STATUS §5e).
- Tracker fallback.
- Per-segment reconstruction after cuts.
- A minimum-registration check.
- Then V4: moving-object separation (`docs/VIDEO_ROADMAP.md`).

### 3.5 Later

- Publish the WebGL viewer as an artifact.
- Render a walkthrough MP4.
- Run the edit demo and an exterior run.
- Write the BENCHMARKS and EVALUATION docs.

The GPU tier needs the owner's approval.

## 4. Where things stand

Exact numbers are in STATUS §5–§7.

**Working and tested on CPU** (4-core Xeon, 15 GB RAM, no GPU):
- **Text → world** (interiors): complete 360° coverage.
  - Completeness 0.99; QC gate passes (runs B and C).
  - A full world takes about 20–34 min.
- **Image → world**, with expansion, quality gates and rollback.
- **Spatial memory**, saved with the world.
- **Exports:** GLB with collider, PLY, .splat and 360° panorama.
- **QC** metrics and gates.
- **Video frame preparation:** keyframes, HUD and letterbox masks, exposure. On by default; measured gains on the
  synthetic suite.
- 60+ unit and integration tests.

**Experimental:**
- **Video → world:**
  - nine-scenario ground-truth suite;
  - geometry F@10cm about 0.31–0.39 on clean video;
  - 4 of 9 scenarios fail in SfM.
- **Exteriors:** the code path exists; no end-to-end run yet.
- **Editing:** implemented; the demo has not been run.
- **Godot export:** written, not yet opened in Godot.
- **Web viewer:** verified headless, not published.
- **Hole depth that keeps the model's shape** (`5a7617c`): unit-tested, no real run yet (run D).

**Not implemented:**
- splat photometric optimization (needs a GPU: gsplat, Apache-2.0);
- an LLM planner;
- custom weights;
- gameplay and animation video modes;
- Unity and Unreal export;
- the public website (concepts only).

**Known visual issues:**
- the "picture frame" slab from the keyframe's FOV-widening step;
- floating fragments in step-out views;
- some floor directions rejected by the orientation gate.

**Session 3 summary (2026-12-10), in order:**
- History restored and pushed to GitHub.
- Environment rebuilt; tests pass.
- Complete-coverage runs A, B and C.
- ChatGPT's seam patch verified.
- Tilted floors traced to the harmonic residual; screened-blend fix `5a7617c`.
- Direction-aware floor and ceiling prompts, and an orientation gate.
- Video V1 suite and baseline.
- Video V2 frame preparation, with the final self-review fixes.
- Website round 1 (dark, set aside).
- Website round 2 (bright, in progress).

## 5. Architecture in one page

```
orbis/
  registry.py        ModelCard (license, commercial flag, RAM, device, cost) + LicensePolicy selection
  budget.py          cost/time estimate, TimingCalibration, fail-closed SpendGuard + ledger
  models/            backends: MoGe-2 (metric depth+FOV+normals, MIT), Depth-Anything-V2-S (Apache),
                     Dreamshaper-8 LCM text2image + inpaint (OpenRAIL-M), CLIPSeg, SigLIP (Apache)
  geometry/          numba CPU renderers (mesh z-buffer, EWA Gaussian splatting), depth->mesh with
                     discontinuity cuts, background layers, Gaussians from RGB-D, robust scale fit,
                     seam fill, TSDF, mesh repair/decimation, smooth depth-correction field
  memory/            SpatialMemory: sparse voxel hash (occupied/free/unknown), ray carving,
                     next-best-view, collision checks, labelled anchors - saved with the world
  planner/           scene_planner.ScenePlanner: scene type (interior/exterior), full-sphere coverage, walk-ins
  pipelines/         core (lift/expand), generate (text/image->world, complete_world), video (SfM+TSDF),
                     video_prep (keyframes, overlay masks, exposure), edit, camera_control (paths, MP4)
  qc/                fidelity, coverage, completeness probe suite, floaters, SigLIP alignment, gates
  export/            3DGS PLY, .splat, textured GLB (xatlas+bake, collider), Godot .tscn, cameras, manifest
  orchestrator.py    Engine: estimate -> spend guard -> pipeline -> save -> QC gate -> export -> report
  cli.py             python -m orbis text2world|image2world|video2world|expand|edit|export|evaluate|render-path
benchmarks/          synthetic rooms, video suite (run_video_suite.py), measure_world.py, demos
design/              homepage concepts (round-1/, concept-1.html, concept-2.html, gallery/), tools/ (Playwright)
docs/                STATUS, AI_HANDOFF_BRIEF, WEBSITE_DESIGN_BRIEF, ARCHITECTURE, AUDIT, PARITY, VIDEO_ROADMAP
results/             measured JSON results and panoramas (the numbers quoted in STATUS)
```

**Conventions:**
- OpenCV cameras: x right, y down, z forward.
- The world frame is the first camera. Units are metres.
- Exports convert to Y-up glTF.
- Gaussian and face labels: -1 = surface, 1 = sky dome, 2 = hidden background layer.

**Text→world first view** (used for the website gallery):
1. `plan = ScenePlanner(models).plan_text(prompt)`.
2. `models.get("text2image")(plan.keyframe_prompt, negative=s.negative_prompt, seed=seed, width=512,
   height=512)`.
3. `keyframe_prompt` is the prompt plus "highly detailed, photorealistic, natural lighting, wide angle, 8k".

## 6. Working habits that matter here

- **Heavy runs:** run them one at a time, in the background, with `nice -n 19`. Shell `sleep` is blocked in the
  cloud harness; wait with until-loops or background tasks.
- **Playwright:** headless Chromium cannot play H.264, so ship WebM next to MP4. `*.mp4` is git-ignored.
- **Logs:** redirect long test or benchmark output to a file and read its tail.
- **Commits:** keep commit messages free of model names.
- **Talking to the owner:**
  - short progress lines;
  - plain language;
  - say clearly what is a mock-up and what is real;
  - ask before anything that costs money or changes the live site.

## 7. Using ChatGPT or another assistant without a shell

- Give it this file, `docs/STATUS.md` and the zip.
- It probably cannot download the 6 GB of model weights or install torch, so it cannot run the pipeline. Use it
  for code review, design, new modules and tests, and docs.
- Return changes as unified diffs or whole files, to be run and tested in a Claude Code session or on the owner's
  computer.
