# Claude Duet changes: handoff and checkpoint

**Branch:** `duet/job-service-lighting` (local; not pushed until the owner says yes).
**Based on:** `9f23f2f` on `claude/practical-tesla-d2761u`, the last engine commit. `design/homepage-r3` (Claude Code,
homepage round 3) branches from the same commit, so both lines merge cleanly into it.
**Written by:** Claude in Claude Duet, working in parallel with Claude Code, 2026-12-10.

## Ground rules kept

- **No existing file was changed.** Everything is in four new packages and four new test files, so it cannot
  conflict with Claude Code's work on the homepage (`design/`, `docs/CHECKPOINT.md`,
  `docs/WEBSITE_DESIGN_BRIEF.md`) or with its next engine jobs (text-to-world run D, the picture-frame fix and
  video V3 in `orbis/pipelines/*`). `docs/STATUS.md` is not touched either: its rows can be added at merge time.
- **No new dependencies.** Standard library, numpy and Pillow only, all already in `pyproject.toml`.
  `docs/AUDIT.md` therefore needs no new licence rows.
- **No spending.** No paid APIs, GPU jobs or credit-spending connectors were used. Jobs still go through the
  engine's fail-closed `SpendGuard`, because the service runs the existing CLI.
- **Honesty labels** follow the repository: 🧪 experimental means unit-tested on synthetic data and not yet run
  on a full real world end to end.

## What was added

| # | Feature | Package | Status | Tests |
|---|---------|---------|--------|-------|
| 1 | Job service: queue, worker, HTTP API, automatic post-processing | `orbis/service/` | ✅ tested with a fake engine; 🧪 not yet run with the real engine | 21 |
| 2 | Lighting estimation from the panorama + KHR_lights_punctual light in the GLB | `orbis/lighting/` | 🧪 synthetic tests pass; run on the two real panoramas in `results/` | 11 |
| 3 | Navigation grid: floor, head room, agent radius, regions, spawn, A* paths | `orbis/navigation/` | 🧪 synthetic rooms pass; not yet run on a real world mesh | 9 |
| 4 | World bundles: single-file `.orbisworld` save/load with checksums | `orbis/bundle/` | ✅ tested | 7 |

### 1. Job service (`python -m orbis.service`)

Why: Orbis had no backend, so the website and an agent have nothing to submit a world to. This is the smallest
real backend: a persistent queue and a JSON API, standard library only.

- `store.py`: SQLite job table (states: preparing, queued, running, done, failed, cancelled, interrupted).
  Rows are claimed atomically. At start-up, jobs left running by a stopped server are marked interrupted.
- `jobs.py`: strict request validation (kind, prompt length, step and frame limits, base64 uploads with type,
  name and size checks, no unknown fields) and the argv for the existing CLI. Nothing goes through a shell.
- `worker.py`: each job runs `python -m orbis <kind> ... --out <job>/world` in its own process group, so it can
  be cancelled or timed out without stopping the server, and model memory is freed after each job. Results come
  from the engine's `report.json` (engine status, estimate, time, spend, QC gate, export files). A failed quality
  gate stays `done`, with `gate_pass: false`, exactly as the CLI reports it.
  After a successful job, `postprocess_job` adds `export/lighting.json`, `export/world_lit.glb`,
  `export/navgrid.json` and `world.orbisworld`. Each step is optional and can never fail the job.
- `api.py` routes: `GET /health`, `POST /jobs`, `GET /jobs?status=&limit=`, `GET /jobs/<id>`,
  `POST /jobs/<id>/cancel`, `GET /jobs/<id>/log?tail=`, `GET /jobs/<id>/report`, `GET /jobs/<id>/files`,
  `GET /jobs/<id>/files/<path>`, `DELETE /jobs/<id>`.
  Safety: it listens on 127.0.0.1 by default and refuses any other address unless `ORBIS_API_TOKEN` is set
  (then every route except /health needs `Authorization: Bearer <token>`). Downloads are confined to the job's
  folder (no `..`), always sent as attachments, and HTML is never rendered on the API's origin.

Example:
```
python -m orbis.service --port 8700 --data .orbis/service
curl -s -X POST localhost:8700/jobs -d '{"kind":"text2world","prompt":"a cozy scandinavian living room","steps":6,"seed":7}'
curl -s localhost:8700/jobs/<id>
curl -s localhost:8700/jobs/<id>/files/export/world_lit.glb -o world_lit.glb
```
Image or video: `{"kind":"image2world","image":{"filename":"room.jpg","data_base64":"..."}}`. Add
`"dry_run":true` for a cost and budget check only.

### 2. Lighting estimation (`python -m orbis.lighting <export dir>`)

Why: the review found no lighting work, and exported GLBs had no lights, so engines showed them flat.

- Reads `export/panorama.png`, using the same direction convention as `export/panorama.py`. Pure-black
  (uncovered) pixels count as unknown, not as darkness. Results are converted to the exported Y-up glTF frame.
- Output (`lighting.json`): 9-coefficient SH irradiance (`sh9_irradiance_at` evaluates it for any normal),
  ambient colour, and a key light classified as `sun`, `area` (window, lamp) or `diffuse`, with its direction,
  colour, solid angle, concentration and strength relative to ambient.
- `world_lit.glb`: a copy of `world.glb` with a `KHR_lights_punctual` directional light pointing the right way.
  Only the JSON chunk is rewritten and the binary chunk is copied byte for byte. Ambient and SH go in
  `scene.extras.orbis_lighting`. A re-run replaces the light instead of adding another.
- Limits, stated honestly: the panorama is 8-bit, so strengths are relative, not lux. A clipped sun is a lower
  bound, and the GLB gives it at least ambient strength. That is a labelled heuristic, written into `notes`.
- Real data: both real panoramas in `results/` (living-room runs) read as `diffuse` with a warm ambient
  (about RGB 0.18, 0.13, 0.09 linear) and no clear key light. That is plausible for soft interior light, but
  nobody has checked it against the scene by eye yet.

### 3. Navigation grid (`python -m orbis.navigation <world dir>`)

Why: "explore the world" needs to know where a person can stand and walk: spawn point, walkable area, collision
and paths for a viewer, game export or an agent.

- Reads `mesh.npz` directly (it doesn't load the full world, so it's fast). Faces labelled sky are ignored. The up
  axis is refined from the floor normals, starting from the world's -Y, which corrects a tilted keyframe.
- Per 10 cm cell, the floor is the lowest supported, near-horizontal layer that has head room
  (`agent_height` 1.6 m above `step_height` 0.25 m). A stray fragment below the floor is skipped. Surfaces more
  than 0.3 m above the capture camera are never floors (ceiling and wall tops). The agent radius
  (0.25 m) keeps away from walls, drops and anything that can't be reached by stepping.
- Regions are step-connected areas. Region 0 is the one under the first camera, where the spawn point is.
  `find_path` is A* with no corner cutting, then line-of-sight smoothing. `navgrid.json` stores floor heights,
  regions, the spawn point in both the world and glTF frames, and stats (walkable and main-region area).

### 4. World bundles (`python -m orbis.bundle pack|verify|info|unpack`)

Why: saving and sharing a world meant copying a folder of many files. One file is easier to save, upload or
download, and checksums catch a broken copy.

- `.orbisworld` is a zip: `bundle.json` (format, version, prompt, size and SHA-256 per file), `world/`,
  optional `export/` and `report.json`. Already-compressed files (npz, png, glb) are stored, not recompressed.
  It is written to a `.part` file first and renamed when complete.
- `verify` checks paths, links, sizes, checksums and missing files without extracting. `unpack` verifies
  first, refuses `..` and absolute paths, enforces a size limit (20 GB by default), extracts to a temporary
  folder and moves it into place only when complete. The result loads with `World.load(<out>/world)`.

## How to test

```
python -m pytest -q tests/test_service.py tests/test_lighting.py tests/test_navigation.py tests/test_bundle.py
```
Result on this branch (CPU-only Linux, Python 3.13, numpy 2.5, Pillow 13): **48 passed in 4.9 s**. These tests
need no models. The repository's existing tests were not re-run here because torch and the rest of the model
stack are not installed in this environment. No existing file changed, so they are unaffected.

Next real-engine checks, once the environment has the full dependencies:
1. Start the service and submit one image2world or text2world job (or `"dry_run":true` first). Confirm that
   it finishes `done` with `gate_pass` and the four post-processing outputs.
2. Open `world_lit.glb` in three.js, Blender or Godot and compare it with `world.glb`.
3. Run `python -m orbis.navigation <job>/world/world` on a real interior. Check the spawn point and the
   walkable area against the panorama.

## Merge notes

- Merge or cherry-pick the branch's commits onto whichever line is current. They only add files, so no
  conflicts are expected.
- Optional follow-ups that **do** touch existing files, for the owner and Claude Code to decide together:
  add `lighting`, `navigation` and `bundle` subcommands to `orbis/cli.py`; call the post-processing from
  `export_all`; add rows to `docs/STATUS.md` and `docs/ARCHITECTURE.md`; have the web viewer use
  `navgrid.json` for walking and collision.
- Not merged and not pushed: both need the owner's approval.

## Checkpoint log

- 23:03 UTC: read the branches and handoffs. Claude Code is on `design/homepage-r3` (homepage round 3). No
  `sync/pc-latest` branch exists yet.
- Commits on this branch, in order: job service (`14e5ada`), lighting (`701d788`), navigation (`6a7870a`),
  bundles, then the post-processing link and this document.


---

# Round 2: Precision AI (branch `duet/precision-inspect`, based on `integration/duet-ef22c63` e8d3ffe)

Follows `docs/COORDINATION.md`: only Duet-owned files changed (`orbis/lighting/`, `orbis/bundle/`,
`orbis/postprocess.py`) plus two new packages. `orbis/service/`, `orbis/jobservice/`, the CLI, the
orchestrator, the website and the workspace page are untouched. No new dependencies (numpy, Pillow only).

## Fixes from COORDINATION.md findings

- **Finding 1 (lighting false sun)** ✅: `estimate_lighting` names a sun or area light only when at least 30% of the
  sphere is visible and the key adds at least 0.3x the ambient light (an 8-bit clipped sun still counts, since its
  ratio is a lower bound). Otherwise it reports `diffuse` with a note saying why, so no directional light is written
  into `world_lit.glb`. New field `confidence` (0 to 1, coverage x key strength); post-processing reports it.
  Both thresholds are parameters (`min_key_coverage`, `min_key_to_ambient`).
- **Finding 4 (damaged bundles)** ✅: a truncated, corrupt or non-zip file now raises `BundleError` from
  `verify_bundle`, `unpack_world` and `bundle_info`, never a raw `zipfile.BadZipFile`.
- Finding 2 (Windows process tree in `orbis/jobservice/`): not done. The job service is the owner's decision and
  the recommendation is to retire it in favour of the engine service, so no further work went into it.

## 5. Automatic visual accuracy inspection (`python -m orbis.inspect <job> [--fix]`) ✅ 🧪

`orbis/inspect/` turns a finished world into a list of located problems, each with the fix that addresses it.
Writes `export/inspection.json` with a 0 to 100 score and a verdict (good / needs fixes / poor).
- **Source-view fidelity by tile** (`compare_views`): re-renders the mesh from each source view's own camera and
  compares it with the view's image. Each tile is labelled `missing` (world shows nothing there), `color`
  (right structure, shifted colour or exposure), `blur` (detail lost), `artifact` (edges the source does not
  have: streaks, ghosts) or `mismatch` (wrong geometry or misplaced content), with pixel boxes for the
  largest regions. Uses the engine's numba rasterizer when installed, otherwise a numpy point renderer.
- **Mesh defects** (`mesh_findings`): loose floaters (and how many hang outside the scene), faces stretched
  across depth edges ("rubber sheet" streaks), small holes, degenerate faces, and floor tilt (via
  `navigation.estimate_up`). Sky faces are ignored.
- **Panorama defects** (`panorama_findings`): visible wrap-around seam, empty share of the sphere, flat poles.
- Post-processing now runs the inspection too (report only; it never changes the world).

## 6. Intelligent geometry corrections (`orbis.correct`) ✅ 🧪

Each step fixes one inspection finding on the mesh arrays and logs what it changed: `remove_degenerate`,
`remove_streaks` (cuts faces stretched across occluding edges, leaving a clean gap), `remove_floaters`
(small loose pieces, never the main body or the sky), `fill_small_holes` (fans small loops; leaves the open
border and real openings), `level_floor` (rotation that puts the measured floor on the world's up axis;
reported, applied only on request because cameras and splats must turn too).
`correct_world(<world dir>)` writes `mesh_corrected.npz` and `corrections.json` (before/after) beside the
original, which is never overwritten.
Overlap note: `orbis/geometry/mesh_ops.repair_mesh` (scipy) also drops small components and thin faces. These
corrections are numpy-only, camera-aware for streaks, and driven by the inspection; merging the two is a later
decision for the owner.

Known limit (🧪): a real floor seen at a grazing angle looks like a streak locally. Tested: on an open 256 px
scene about 5% of the floor faces, all within about 2 degrees of the horizon, are flagged. The threshold
(`min_angle=0.08`) was raised from 0.02 after that check flagged 28%.

## Round 2 tests

```
python -m pytest -q tests/test_inspect.py tests/test_lighting.py tests/test_bundle.py tests/test_navigation.py tests/test_jobservice.py
```
**61 passed** (CPU-only Linux, Python 3.13, numpy 2.5, Pillow 13). `tests/test_service.py::test_postprocess_...`
(Claude Code's) fails in this environment with or without these changes: its export job needs the numba
renderer, which is not installed here. Please re-run it on the PC.

### Full repository suite (after the owner approved installing the repo's own packages)

Installed here from PyPI, all listed in `pyproject.toml`: scipy, numba, scikit-image, opencv-python-headless,
trimesh, xatlas, fast-simplification, pyyaml, imageio. Not installed: torch, transformers, diffusers, pycolmap.

`python -m pytest -q --ignore=tests/test_completion.py --ignore=tests/test_video_prep.py --ignore=tests/test_video_sfm.py`
**154 passed, 1 skipped, 4 failed in 36 s.** All 4 failures need torch (`test_assistant.py` x2, the edit job
and the estimate job in `test_service.py`). The three ignored files need torch or pycolmap at import. The engine
service's post-processing test now passes with the inspection step included. With numba present the inspection
uses the engine's triangle rasterizer (verified: `renderer: "triangles"`).

## 7. Camera-tracking quality for video worlds (`orbis.inspect.sfm`) ✅ 🧪

`sfm_findings` judges a COLMAP result: share of frames placed, longest lost run (cuts, blur, fast turns),
reprojection error (median, p90, per frame), widest ray angle per point (parallax), baseline to depth, yaw span
and feature spread, each problem with a fix. `filter_sparse_outliers` drops points that reproject more than 4 px
off before they correct depth and exposure. `video_to_world` now runs both after SfM, logs the result and stores
it in `world.meta["sfm_quality"]`. Real COLMAP check on a rendered sideways walk: 8 of 9 frames placed, median
reprojection 0.28 px, no issues. A rotation-only clip still fails SfM (too few 3D points), as STATUS §5e
records; that is the next item.

## 8. Rotation-only video fallback (`orbis/pipelines/rotation_track.py`) ✅ 🧪

A camera that turns in place gives COLMAP nothing to triangulate, so these clips made no world (STATUS §5e).
Now, when `run_sfm` fails with "SfM failed", `video_to_world` (new setting `rotation_fallback=True`) tracks the
clip with frame-to-frame homographies: SIFT on contrast-boosted frames, RANSAC, R = K^-1 H K, chained to the first
frame, and the focal length self-calibrated as the one that makes every homography closest to a rotation. If the
frames do not fit a camera turning in place (few inliers or no focal works), the original SfM error is raised
with the reason added. With no SfM points to fix each frame's depth scale, neighbouring depth maps are chained to
agree along shared rays. `world.meta["rotation_only"]` is set and `sfm_quality` gets a `rotation_only` note.
`run_sfm` and `pick_sfm_model` are unchanged (Claude Code's no-3D-points test still passes).

Measured: exact rotation warps, rotation error under 0.1° and focal within 1-2%. The benchmark rotation scenario
(12 frames, 100° pan) through real COLMAP: SfM fails as before, the fallback places all 12 frames, focal 228.9 px
(true 228.5), depth scale drift of ±15% injected per frame is chained out, F-score at 10 cm 0.86. A moving
camera is rejected, not mistaken for a rotation. Tests: `tests/test_rotation_track.py` (7). Full suite: 205
passed, 1 skipped, 0 failed (100 s).

## 9. Flow + depth fallback tracker (`orbis/pipelines/flow_track.py`) ✅ 🧪

When SfM fails and the frames are not a camera turning in place (the rotation check now also rejects clips whose
matches fit a moving camera clearly better than a homography), `video_to_world` tracks the clip with
forward-backward Lucas-Kanade corners, lifts them with the depth model's depth and solves each next camera with
PnP + RANSAC. Each frame's depth scale is chained to the previous link, so depth-model scale drift does not leak
into the path. A cut or lost frame ends a run and the longest run is kept. The lifted points go downstream as
SfM-style sparse tracks, so per-frame depth fitting and exposure work unchanged, and the depth predictions made
for tracking are reused. The setting is now `fallback_tracking=True`; `world.meta["tracking"]` is "sfm",
"rotation" or "flow", and `sfm_quality.fallback_tracker` records what ran.

**All 9 suite scenarios now make a world** (real COLMAP, frame preparation on, 24 frames at 480x360). Depth here
is an oracle (ground truth with a ±10% scale error per frame), not MoGe, so geometry numbers are not comparable
with STATUS §5e; registration and pose error are the point:

| Scenario | Tracker | Frames | Pose error (ATE) | F@10cm |
|---|---|---|---|---|
| clean / moving_object / hud / exposure | SfM | 24 | 2.8-6.2 mm | 0.12-0.31 |
| blur_dup | SfM | 20 | 4.8 mm | 0.38 |
| cel (was: no world) | flow | 24 | 4.8 mm | 0.54 |
| rotation (was: no world) | rotation | 24 | 0 (tripod) | 0.85 |
| cut (was: no world) | flow, longest segment | 12 | 3.7 mm | 0.90 |
| lowtex (was: no world) | flow | 24 | 10.9 mm | 0.28 |

Tests: `tests/test_flow_track.py` (7) and `tests/test_rotation_track.py` (7). Full suite: 212 passed, 1 skipped,
0 failed (112 s). Next: rerun these four with the real depth model once its weights are on the machine.

**Every scene of a cut video:** `video_to_worlds(...)` reconstructs each segment between cuts (at least 6 input
frames) as its own world, in video order, with `meta["segment"]`; `VideoPrep(segment=k)` picks one segment for
`video_to_world`, whose single-world contract is unchanged. Test: the cut scenario gives two worlds, frames 0-11
and 12-23, each with pose error under 10 cm.

## 10. Image-to-world accuracy benchmark and depth corrections (round 3) 🧪

`benchmarks/image_accuracy.py` scores an image world against a known synthetic room: at the photo's camera and at 4
held-out cameras (strafe 0.25 m, dolly 0.3 m, turn 12°, rise 0.15 m; scored only where the photo saw the surface),
plus depth AbsRel, edge-band AbsRel, floor RMS and streak share. Two opt-in corrections in `image_to_world_view`:
`Settings.depth_plane_flatten` (`orbis/correct/depth_planes.py`) and `Settings.depth_edge_snap`
(`orbis/correct/depth_edges.py`). Simulated "soft" depth (true depth + soft edges + 5% warp + noise), 4 rooms:

| Variant | held-out PSNR | held-out AbsRel | floor RMS |
|---|---|---|---|
| oracle (ceiling) | 39.62 dB | 0.0006 | 0.15 cm |
| plain | 37.58 | 0.0164 | 3.24 cm |
| plane flatten | 37.38 | 0.0158 | 2.88 cm |
| edge snap | 37.47 | 0.0172 | 3.24 cm |

Both stay off by default until `docs/REAL_MODEL_TESTS.md` §4 runs with the real model. Tests:
`tests/test_depth_refine.py` (6). Full suite 219 passed, 1 skipped, 0 failed.

## 11. First real-model results (round 3)

huggingface.co became reachable at 01:07 UTC. MoGe-2 ViT-S on CPU: all 9 video suite scenarios make a world, pose
error < 3 cm; image worlds have 4.7% depth AbsRel and 36.9 dB held-out PSNR. Rotation-only scoring now takes scale
from depth. Details and tables: `docs/REAL_MODEL_TESTS.md` §3-§4.

## 12. Real-footage benchmark on TUM RGB-D (round 4) ✅ 🧪

**Real footage, true depth and camera path.** `benchmarks/tum_rgbd.py` loads a TUM RGB-D sequence (Sturm et al.
2012, CC BY 4.0; hand-held Kinect video, motion-capture camera path, registered depth / 5000 = metres),
undistorts it with the published calibration and samples it like `load_frames` samples a video (max_frames x 4
candidates for keyframe selection; every 4th frame for a run without it). Orbis sees only the colour frames.
Scores: `video_metrics.reconstruction_metrics` (Sim(3), pose ATE, depth AbsRel / delta1, F-score against the fused
Kinect depth) plus **novel views**: both worlds rendered from 8 true cameras that neither run used as input
(rotation fitted to the camera orientations, `align_with_orientations`), scored against the real frame (PSNR) and
the Kinect depth (median relative error, share within 10 %). Kinect depth has ~1-2 % noise and holes, so a few
percent is the floor. Command: `python -I benchmarks/tum_rgbd.py <sequence> --seconds 10 --out compare/x.png`.

Results (Dec 11 04:15 UTC, CPU, MoGe-2 ViT-S, 24 frames; initial = no video prep, improved = `VideoPrep()` with
the cut fix below; JSON in `results/tum/`, pictures in the backup folder `compare/`):

| clip (seconds) | run | registered | pose ATE | depth AbsRel | F@10cm | novel-view depth err (median) | novel-view PSNR |
|---|---|---|---|---|---|---|---|
| fr1_xyz (0-10) | initial | 23/23 | 1.1 cm | 5.7 % | 0.79 | 2.4 % | 13.9 dB |
| fr1_xyz | improved | 23/23 | 1.0 cm | 5.9 % | 0.70 | 3.4 % | 13.9 dB |
| fr1_desk (0-10) | initial | 12/22 | 2.0 cm | 6.1 % | 0.58 | 4.3 % | 12.4 dB |
| fr1_desk | improved | 16/22 | 1.0 cm | 5.6 % | 0.86 | 2.6 % | 11.9 dB |
| fr2_desk_with_person (20-35) | initial | 24/24 | 0.8 cm | 4.1 % | 0.98 | 4.2 % | 15.6 dB |
| fr2_desk_with_person | improved | 24/24 | 0.8 cm | 4.2 % | 0.96 | 4.6 % | 15.7 dB |

**Finding 1, fixed: false scene cuts on real hand-held video.** Before the fix, `VideoPrep` split fr1_xyz into 4
"scenes" (Lucas-Kanade kept < 30 % of tracks on 70-140 px moves between sampled frames) and reconstructed 9 frames
of one: depth AbsRel **0.54** against 0.06 without prep. `video_prep.same_scene` now checks a low-survival step
with ORB matches and a RANSAC fundamental matrix; >= 50 inliers and >= 50 % of matches = same place, not a cut
(TUM same-place steps 70-590 inliers; another office and the synthetic cut <= 31). Synthetic suite: identical
keyframes and segments on all 9 scenarios (the check is never reached there), so earlier results are unchanged.
Tests: `tests/test_same_scene.py`, `tests/test_tum_rgbd.py`.

**Open weaknesses seen on real footage:** fast motion still loses frames (fr1_desk 6 of 22 unregistered, motion
blur); novel-view colour is poor (12-16 dB: splats are blurry and dotty, flying pixels at depth edges smear dark
monitors into the background); video prep lowers the fused-surface F-score on fr1_xyz (0.79 -> 0.70); the person
in fr2_desk_with_person is not in the 20-35 s window (sequence covers it later; to test).

## 13. Picture quality on real footage (round 4, in progress, not finished) 🧪

Owner's priority from 2026-12-11 04:27 UTC: sharp textures, accurate colour, clean edges, no ghosting, smearing or
floating geometry, measured on held-out camera angles, without losing the depth and camera-path accuracy.

**Added (off by default, so nothing changes unless switched on):** `Settings.video_depth_edges` = "off" |
"snap" | "drop" (orbis/pipelines/core.py). In `video_to_world` it treats the soft band at depth edges in each
frame's aligned depth before fusion: "snap" uses `correct.depth_edges.snap_depth_edges` (near or far side by
colour), "drop" leaves the band out (`edge_band`) so neighbouring frames fill it. `world.meta["video_depth_edges"]`
records per-frame stats. `benchmarks/tum_rgbd.py` now takes Settings overrides after a bar:
`--after "default|video_depth_edges=drop"`.

**A/B, real footage (TUM, Dec 11 04:22-04:35 UTC; before = VideoPrep default, after = default + "drop"; JSON in
results/tum/ab_edges/, pictures in the backup folder compare/ab_edges/).** Only two of six planned runs finished:

| clip | run | depth AbsRel | F@10cm | novel-view depth err | novel-view PSNR | novel-view coverage |
|---|---|---|---|---|---|---|
| fr1_xyz | default | 5.9 % | 0.69 | 3.4 % | 13.9 dB | 0.99 |
| fr1_xyz | + drop | 5.3 % | 0.70 | 3.4 % | 13.1 dB | 0.94 |
| fr1_desk | default | 5.6 % | 0.85 | 3.3 % | 12.1 dB | 0.95 |
| fr1_desk | + drop | 5.0 % | 0.84 | 3.2 % | 12.2 dB | 0.92 |

Reading: "drop" lowers depth error by ~0.6 points on both clips and leaves surface F-score and novel-view depth
about the same, but leaves small holes (coverage -3 to -5 points), which costs colour PSNR on fr1_xyz. Not yet
run: fr2 with "drop", every "snap" run, and the synthetic-suite regression check. Keep it off until those run
and the holes are filled (e.g. drop only where a neighbouring frame covers the pixel).

**Picture quality on held-out frames (fr1_xyz, 3 held-out frames whose poses SfM estimated, so no alignment
error; scripts/diag_round4/colour_exp.py):**

| splats | count | PSNR | SSIM |
|---|---|---|---|
| pipeline as it is (stride 2, dedup 3 px) | 273k | 16.6 dB | 0.547 |
| same + visibility-aware multi-view colour blending | 312k | 16.6 dB | 0.567 |
| stride 1, dedup 1 px | 2.07M | 16.0 dB | 0.546 |
| stride 1, dedup 1 px + blending | 2.07M | 16.4 dB | 0.564 |
| stride 1, dedup 1.5 px + blending | 1.39M | 16.5 dB | 0.569 |

Reading: blending each splat's colour from every frame that sees it unblocked (depth test 3 %, robust weighted
mean) raises SSIM by ~0.02 at no PSNR cost; more splats alone do not help. The held-out PSNR (~16.6 dB) is the
honest picture-quality number for now; the 12-16 dB in §12 also includes the error of aligning true cameras. The
big lever left is optimising the splats against the photos (colour, opacity, size, position), which no part of
Orbis does yet.

**Found: fr1_desk registration varies between runs.** The same 24 keyframes registered 23/24 in a direct
`video_to_world` call (04:27 UTC) and 16/24 inside the benchmark (04:29 UTC). Likely COLMAP's multi-threaded
mapping is not deterministic; to confirm by repeating with a fixed seed / one thread.

## 14. Picture quality: colour blending and photometric splat refinement (round 5, `duet/picture-quality`) ✅ 🧪

**What changed (all off by default, nothing existing is weaker):**
- `orbis/correct/colour_blend.py`, `Settings.video_colour_blend`: each fused splat takes a visibility-checked
  (depth test), outlier-rejecting, 1/z^2 and sharpness-weighted mean colour over every captured frame that sees it,
  instead of the colour of the one frame it was lifted from. Removes per-frame noise, exposure flicker and
  single-frame speckle. 5 tests.
- `orbis/render/splat_torch.py`: differentiable EWA splat renderer in plain PyTorch on CPU, matching
  `orbis.geometry.raster.render_gaussians` (same blur, radius and alpha constants; mean abs diff ~2e-6).
- `orbis/render/refine.py` `refine_splats`: optimises splat colour, opacity and size (positions optional, bounded)
  against the captured photos, L1 + SSIM with a per-frame exposure gain/bias. Pixels that no captured photo
  trusts (static HUD/logo/letterbox, permanent sky) are left out of the loss and the score. **The result is kept
  only if held-out PSNR rises and SSIM holds** on views it never trained on, scored with the production renderer;
  otherwise the input cloud comes back unchanged. 5 tests.
- Benchmarks: `benchmarks/picture_quality_ab.py` (video suite, real COLMAP shared by all variants, simulated sensor
  noise 4 levels and a simulated-monocular "soft" depth), `benchmarks/tum_picture_quality.py` (TUM real footage,
  Kinect depth as the geometry input, real COLMAP shared by all variants).

**Results** (PSNR dB / SSIM of a held-out frame against the clean reference; geometry unchanged in every row):

| scene (synthetic, `results/picture_quality_ab_soft_masked.json`) | default | blend | blend + refine (200 steps) |
|---|---|---|---|
| clean room | 27.95 / 0.817 | 28.34 / 0.854 | **34.02 / 0.940** |
| exposure flicker | 20.74 / 0.745 | 21.00 / 0.796 | **23.61 / 0.881** |
| blurred + duplicate frames | 28.05 / 0.806 | 28.47 / 0.848 | **33.28 / 0.922** |
| HUD overlay | 13.52 / 0.499 | 14.10 / 0.577 | **14.78 / 0.765** |
| moving object | 21.31 / 0.656 | 21.49 / 0.691 | **24.17 / 0.871** |

Before the overlay mask the HUD scene got worse with refinement (14.2 -> 12.8 dB: the refiner painted the HUD onto
the wall behind it and the held-out views, which carry the same HUD, did not catch it); kept in
`results/picture_quality_ab_soft.json` as the before-fix record. Pictures: owner's backup folder
`orbis-engine/compare/round5_final/` (reference | default | after | error x4 | error x4).

TUM fr1_xyz real footage (Kinect depth as geometry input, 24 frames, 3 held-out real photos,
`results/tum/picture_quality_fr1_xyz_kinect.json`): held-out PSNR 17.72 -> 18.28 (blend) -> **19.22 dB**, SSIM
0.517 -> 0.563 -> **0.653** (run before the overlay mask: 19.39 / 0.659). Novel views from the true camera path:
depth error unchanged (median 6.3% -> 6.2%), coverage 0.959 -> 0.967, but PSNR 14.11 -> 13.87 dB: refinement fits
the captured viewpoints and does not yet help far-off views. Labelled honestly; next step is a held-out set that
includes the far end of the path and a stronger size/opacity regulariser.

**Not wired into `video_to_world` yet.** Next: `Settings.video_splat_refine` (iterations, 0 = off), run after
fusion with the captured views as train and holdout views as the gate. Cost on 4 CPU cores: ~1 s per step at
240x180 for 180k splats (200 steps ~3.5 min).

## Round 2 checkpoint log

- 23:44 UTC: read `sync/pc-latest` (995a362) and `integration/duet-ef22c63` (e8d3ffe), COORDINATION.md and
  CHECKPOINT.md. Branched `duet/precision-inspect` from e8d3ffe.
- Commits: lighting gates + bundle errors, then inspection + corrections + post-processing hook + this section.
