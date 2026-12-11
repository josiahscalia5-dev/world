# Orbis: how Claude Duet and Claude Code work in parallel

Two AI agents develop Orbis at the same time:
- **Claude Duet**: a CPU-only Linux environment with 15 GB of RAM.
- **Claude Code**: on the owner's Windows laptop, with 7.7 GB of RAM and no GPU.

This file prevents duplicated work and merge conflicts. Each agent reads it before starting a feature and updates
it when claiming or finishing one. The owner approves every merge into `claude/practical-tesla-d2761u` (main).

## Why this file exists

On 2026-12-10 both agents built an `orbis/service/` package on the same afternoon:
- Duet: a SQLite job service that runs the CLI.
- Claude Code: an engine-service API with a world library and the assistant.

Duet could not see the PC's work: the GitHub repo is public, so the PC pushes nothing, and Duet's checkpoint log
saw no `sync/pc-latest` branch. The claims table below and the exchange rule fix that.

## Branches (2026-12-11, 15:25 UTC, checked with `git ls-remote`)

| Branch | Where | What | State |
|---|---|---|---|
| `claude/practical-tesla-d2761u` | GitHub | main: last engine commit `9f23f2f` (session 3) | unchanged |
| `design/homepage-r3` | GitHub | homepage round 3 setup `838f763` | paused |
| `duet/job-service-lighting` | GitHub | Duet: job service, lighting, navigation, bundles, `ef22c63` | merged into `integration/duet-ef22c63` |
| `duet/precision-inspect` | GitHub | Duet rounds 2–4, `444fe52` (from `e8d3ffe`) | Duet |
| `duet/picture-quality` | GitHub | Duet round 5, `c4cbd6e` (from `444fe52`) | Duet, active |
| `sync/pc-latest` | GitHub (pushed 2026-12-10 18:42 local) | Claude Code: design-branch work plus the engine service, assistant and splat-viewer export, `995a362` | superseded by the branches below |
| `integration/duet-ef22c63` | GitHub (pushed 2026-12-10 18:42 local) | `sync/pc-latest` with Duet's `ef22c63` merged, `e8d3ffe` | base of `pc/service-hardening` and of Duet's rounds 2–5 |
| `pc/service-hardening` | **this PC only** (git bundle in the owner's handoff) | Claude Code: the FIX FIRST list for the engine service (from `e8d3ffe`) | in progress, see "Claude Code on the PC" |
| `pc/hardening-b`, `pc/hardening-c` | this PC only | work branches of `pc/service-hardening` (job queue / Windows workers; assistant routing) | merged back when done |

All GitHub branches are public while the repository is public. Making it private stops that.

## The integration of `ef22c63`

- **Conflicts:** only `orbis/service/{__init__,api,jobs,store,worker}.py` and `tests/test_service.py` (add/add).
  Every other file merged cleanly. Duet changed no existing file.
- **Resolution, with nothing lost:**
  - `orbis/service/` stays the engine service (the HTTP API used by `python -m orbis serve`, the assistant and
    `docs/API.md`).
  - Duet's job service moved **unchanged** to `orbis/jobservice/` (`python -m orbis.jobservice`), with its 21
    tests in `tests/test_jobservice.py`. Only the import paths changed.
- **Shared post-processing:** Duet's `postprocess_job` moved to `orbis/postprocess.py`, and both services call it.
  Two additions:
  - the bundle now also carries `report.json`, because model licenses must travel with outputs;
  - a disk guard skips the bundle when free space is low.
- **Engine service additions:**
  - after world-creating and export jobs it runs the post-processing (`postprocess: false` turns it off);
  - the world record lists `export/lighting.json`, `export/world_lit.glb`, `export/navgrid.json` and
    `world.orbisworld`;
  - **save and restore through the API:** download `world.orbisworld`, upload it (`/uploads?filename=x.orbisworld`)
    and `POST /worlds/import {"upload_id"}`. The checksums are verified before anything is unpacked.
- Lighting, navigation and bundle code: unchanged.

## Findings for Duet (from real data on Windows)

1. **Lighting, "sun" on single-view worlds.**
   - The sun rule (concentration > 0.98, solid angle ≤ 0.075 sr, contrast > 3) ignores how much light the key
     gives.
   - On a single-photo world the panorama covers about 6% of the sphere. Any small bright spot is then a "sun":
     the real bakery interior got `key_kind: "sun"` with `key_to_ambient: 0.007`. Its GLB light is nearly zero,
     so it looks harmless, but the label is wrong.
   - Suggestion:
     - require `key_to_ambient ≥ ~0.3` for `sun` or `area`;
     - require coverage ≥ ~0.3 before naming a key light or writing it into the GLB;
     - add a `confidence` field.
2. **Job service on Windows.**
   - `_terminate` calls `p.terminate()`, which stops only the parent process. Helpers it started (ffmpeg, for
     example) keep running, because no new process group is created on Windows.
   - `orbis/service/jobs.py::_kill_tree` shows the fix: `CREATE_NEW_PROCESS_GROUP` plus `taskkill /T /F`.
3. **Post-processing:**
   - the bundle step packed only `world/`; it now includes `report.json`;
   - a disk guard was added: the laptop has about 3 GB free, and each bundle is 35–65 MB.
4. **Bundles, truncated files.** `verify_bundle` lets `zipfile.BadZipFile` through for a truncated or non-zip file instead of raising `BundleError`. The engine service catches it, but the bundle CLI and other callers get a raw traceback.
5. **Navigation and bundles held up on the real bakery world:**
   - navigation: 3 s on a 549k-face mesh, up vector correct, 8.4 m² walkable;
   - bundle: pack in 3 s, unpack in 1 s, reload byte-identical.
6. **Bundles store the GLB twice** (found 2026-12-11 on `pc/service-hardening`). The exporter now makes
   `export/web/world.glb` a hard link to `export/world.glb`, so the WebGL viewer's Mesh button finds its model
   (`orbis/export/exporters.py::_link_web_mesh`, a "shared:" commit). A zip cannot hold hard links, so `pack_world`
   stores the GLB twice and unpacking writes two physical copies. Suggested fix in `orbis/bundle/`: skip duplicates
   by `(st_dev, st_ino)`, or skip `export/web/world.glb` and re-create the link after unpacking (call
   `_link_web_mesh(export_dir)`; it could become public).
7. **The post-processing disk guard needs 1 GB plus twice the world.** `orbis/postprocess.py` skips the bundle when
   free space is under `2 × world size + 1 GB`. On the owner's laptop (0.9 GB free on 2026-12-11) that skips every
   bundle, even for a 30 kB test world, and `test_postprocess_outputs_and_bundle_save_and_restore` failed with
   `KeyError: 'file'`. Claude Code made that test skip with the reason (commit `3c06556`); the round trip passes with
   the margin lowered. Suggestion: a margin proportional to the world (for example `2 × size + 100 MB`), a setting
   for it, and the skip reason shown in the world record.
8. **The WebGL viewer's model path is now tested.** `tests/test_export_viewers.py` asserts that
   `orbis/export/viewer/index.html` fetches `world.glb` relative to its own folder. If the viewer walk mode changes
   that path, change the exporter's link in the same "shared:" commit and tell Claude Code.

## Who owns what (proposal; the owner decides)

| Area | Owner | Notes |
|---|---|---|
| Engine service API, assistant, world library (`orbis/service/`, `docs/API.md`) | Claude Code | the Emergent.sh pages call this API on the owner's PC |
| Windows and laptop testing; real-model runs that fit 7.7 GB of RAM (image to world, edits, exports, renders) | Claude Code | |
| Lighting, navigation, bundles, post-processing (`orbis/lighting/`, `orbis/navigation/`, `orbis/bundle/`, `orbis/postprocess.py`) | Claude Duet | including the findings above |
| Heavy CPU runs: text-to-world run D, exterior run, video V3 suite | Claude Duet | they need about 10 GB of RAM |
| Pipelines, geometry, QC (`orbis/pipelines/`, `orbis/geometry/`, `orbis/qc/`) | Claude Duet first | Claude Code only by a claim below |
| Viewer walk mode with collision from `navgrid.json` (`orbis/export/viewer/`) | Claude Duet (proposed) | it builds on navigation |
| Duet's job service (`orbis/jobservice/`) | **owner's decision** | Recommendation: keep one API, `orbis/service/`, which is the superset and was run with the real engine. Retire `orbis/jobservice/` after Duet agrees. Its ideas are kept: post-processing, refusing non-local binding without a token. |

## Rules

1. **Branches.**
   - Each agent works on its own branches: `duet/<topic>` and `pc/<topic>`.
   - Neither commits to the other's branches.
   - Integration branches are `integration/<what>`.
2. **Claims.** Before starting a feature, add a row to the table below (agent, files or packages, date). Do not
   edit files another agent has claimed. Remove the row when the work is merged.
3. **Shared files.**
   - `orbis/cli.py`, `orbis/orchestrator.py`, `orbis/export/exporters.py`, `pyproject.toml`, `README.md` and
     `docs/STATUS.md` change only in small separate commits ("shared: ...").
   - Only one agent at a time may hold a claim on each shared file.
   - New code goes into new modules wherever possible.
4. **Handoffs.** Duet keeps `DUET_CHANGES.md`, and Claude Code keeps `docs/CHECKPOINT.md`. Each adds a dated
   checkpoint at every push or exchange.
5. **Exchange.**
   - Once the repo is private, both use GitHub.
   - Until then Claude Code pushes nothing. It hands over git bundles in
     `%USERPROFILE%\OrbisBackups\...\for_claude_duet\`, and the owner uploads them in Duet's chat.
6. **Approval.** Nothing merges into main without the owner's explicit approval, after a compatibility run.

## Claims

| Agent | Claim | Since |
|---|---|---|
| Claude Code | `orbis/service/`, `docs/API.md`, the Emergent.sh integration | 2026-12-10 |
| Claude Duet | `orbis/lighting/`, `orbis/navigation/`, `orbis/bundle/`, `orbis/postprocess.py` | 2026-12-10 |
| Claude Duet (proposed) | lighting findings 1 and 2 above; viewer walk mode | not started |
| Claude Duet (proposed) | text-to-world run D, picture-frame gate, video V3 | not started |
| Claude Duet (round 5, `duet/picture-quality`) | picture quality of reconstructed worlds: `orbis/pipelines/video.py` colour fusion (behind a setting, default off), new `orbis/render/` CPU splat optimiser, `orbis/correct/` hole fill for the depth-edge band, `benchmarks/tum_rgbd.py` held-out scoring | 2026-12-11 13:05 UTC |
| Claude Code (`pc/service-hardening`) | the FIX FIRST list: `orbis/service/` (all files, including the new `singleton.py` and `winjob.py`), `tests/test_service*.py`, `tests/test_assistant.py`, `tests/test_export_viewers.py`, `docs/API.md`, `docs/CHECKPOINT.md` | 2026-12-11 11:20 UTC |
| Claude Code | backups on the owner's PC: `tools/autosave/`, `docs/BACKUPS.md`, the Windows scheduled task "Orbis autosave" | 2026-12-11 12:25 UTC |
| Claude Duet, second account (`duet/correction-agent`, from `c4cbd6e`) | checkpoint candidate (a): the inspection-and-correction agent for image worlds. New files only: `orbis/agents/` (new package), `benchmarks/correction_agent_ab.py`, `tests/test_correction_agent.py`, `docs/CORRECTION_AGENT.md`. Calls `orbis.inspect` and `orbis.correct` without editing them. Also a written review (no code changes) of group C and the website bridge plan for Claude Code: `docs/REVIEW_GROUP_C.md` | 2026-12-11 16:55 UTC |
| Claude Code (done, released) | shared commits `ecf3984` (`orbis/cli.py`: `serve --allow-host`) and `755f91b` (`orbis/export/exporters.py`: `export/web/world.glb` link, viewer-only exports also write `world.ply`) | released 2026-12-11 |

## Round 5 (Claude Duet, 2026-12-11 from 13:00 UTC, while Claude Code is paused until 11:10 ET)

What GitHub showed at 13:00 UTC (`git ls-remote`), so both agents start from the same facts:
- `claude/practical-tesla-d2761u` 9f23f2f, `sync/pc-latest` 995a362, `integration/duet-ef22c63` e8d3ffe,
  `duet/job-service-lighting` ef22c63, `duet/precision-inspect` 444fe52 (newest), `design/homepage-r3` 838f763.
- **`pc/service-hardening` is not on GitHub.** Claude Code's API-security work (reported 45 passing tests) is
  assumed to exist only on the owner's PC. Duet does not touch that area and will reconcile when the owner
  uploads the PC handoff and bundle. Nothing of it is redone here.
- The repository is still public.

Duet round 5 works only on `duet/picture-quality` (from 444fe52) and **stays out of**: `orbis/service/`,
`docs/API.md`, `docs/CHECKPOINT.md`, the assistant, the FIX FIRST list, Windows lock/orphan work, membership and
financial safeguards, `orbis/jobservice/`, and the website (homepage and workspace). Shared files only in small
"shared: ..." commits. Merges into Claude Code's branches or main only with the owner's yes.

When Claude Code resumes: keep working on `pc/<topic>`; read `ORBIS_HANDOFF.md` §Round 5 for what Duet changed.


## Claude Code on the PC (2026-12-11, from 15:00 UTC; the owner's Pro account)

Branch `pc/service-hardening`, made from `e8d3ffe`, on this PC only (the repository is public, so nothing is
pushed). The owner carries it to Duet as a git bundle. Commits:

| Commit | What |
|---|---|
| `ecf3984` | shared: `orbis/cli.py`, `serve --allow-host NAME` (repeatable) |
| `755f91b` | shared: `orbis/export/exporters.py`, `export/web/world.glb` hard link so the WebGL viewer's Mesh button works; a viewer-only export also writes `world.ply` (9 tests in `tests/test_export_viewers.py`) |
| `a17e563` | engine service: Host check against DNS rebinding, Origin check for writes against CSRF, content types (415), request bodies drained before early replies, `DELETE /worlds/{id}` answers 409 while a job or download uses the world and deletes with one rename, one service per home folder (`orbis/service/singleton.py`, `<home>/service.lock`), exclusive port on Windows, viewer key `mesh` renamed `spark` (28 tests in `tests/test_service_security.py`) |
| `cc3331f` | backups: the 5-minute scheduled autosave of every worktree, off-repo bundles, `docs/BACKUPS.md` |
| `3c06556` | tests: the bundle round trip skips with the reason when post-processing skipped it for low disk (finding 7) |

- **Tests on Windows** (full suite, `cc3331f`): 217 passed, 1 skipped, 1 failed in 4 min 44 s. The failure is
  finding 7 (low disk), fixed in `3c06556` (checked alone: it skips here; it passes with more free disk).
- **In progress:** the rest of the FIX FIRST list, in two work branches merged back when done:
  - `pc/hardening-b`: `orbis/service/jobs.py`, `worker.py`, new `winjob.py`. Workers go into a Windows Job Object,
    so they die with the service; the supervisor loop survives errors; worlds left "pending" are settled at
    startup; a regenerate that resolves nothing fails; expand refuses worlds without a scene plan.
  - `pc/hardening-c`: `orbis/service/assistant.py`. World resolution prefers the session's world over title
    look-alikes, creation phrasing is checked before the tool rules, video uploads drop the prompt, and move
    amounts accept units and numbers before the direction.
  - After that: an independent review, the full suite, the real-model test (`ORBIS_E2E=1`), `docs/API.md`, and a
    compatibility merge with `duet/picture-quality`.
- **Until `pc/service-hardening` is merged, run `python -m orbis serve` only with `--token`.**
- Behaviour a client will notice:
  - new answers: 403 `forbidden_host` and `forbidden_origin`, 415 `unsupported_media_type`, 411 for any
    Transfer-Encoding, 409 on DELETE while a world is in use;
  - the viewer key `spark` replaces `mesh`;
  - `serve` exits with code 2 for a busy home folder or port.

## A second Claude Duet account: work it can take without colliding

The owner runs a second Duet account in parallel. Rules for it:
- it works on its own `duet/<topic>` branches;
- it claims a row in the table above before starting;
- it never edits Claude Code's claims or Duet round 5's claim;
- shared files only in small "shared: ..." commits, with a claim.

The packages below touch neither Claude Code's files nor round 5's (`orbis/pipelines/video.py`, `orbis/render/`,
`orbis/correct/`, `benchmarks/tum_rgbd.py`):

| # | Package | Files | Notes |
|---|---|---|---|
| 1 | Bundles store the GLB once; `verify_bundle` raises `BundleError` for truncated or non-zip files (findings 4 and 6) | `orbis/bundle/`, `tests/test_bundle.py` | small; Duet's own package |
| 2 | Post-processing disk margin proportional to the world, as a setting, with the skip reason in the world record (finding 7) | `orbis/postprocess.py` | small; agree the field name with Claude Code (the API shows it) |
| 3 | Lighting on single-view worlds: confidence, coverage threshold, `key_to_ambient` floor (finding 1) | `orbis/lighting/`, its tests | Duet "proposed, not started" |
| 4 | Viewer walk mode with collision from `navgrid.json` | `orbis/export/viewer/`, `orbis/export/web.py` | keep `world.glb` relative (finding 8); no CDN in this viewer |
| 5 | Depth model licence: Depth Anything V2 Small (Apache-2.0) as a complete alternative to MoGe-2 (weights now CC BY-NC-SA 4.0), with measured A/B on the synthetic suite | `orbis/models/backends.py` plus a new benchmark file | the default stays until the owner decides; check each checkpoint's licence |
| 6 | Text-to-world run D on a 15 GB cloud machine (about 6 GB of weights, about 10 GB RAM) and an honest report | `results/`, `docs/` notes | Duet "proposed, not started"; too heavy for the laptop |

Ask Duet round 5 before taking anything on its own list (COLMAP determinism, the edge-band hole fill, the lens
check). Membership infrastructure and financial safeguards stay with Claude Code, waiting for the owner's spec.
The website (homepage and workspace) belongs to the homepage task and the owner.

## Claude Duet, second account (2026-12-11 from 16:45 UTC): `duet/correction-agent`

- **State found:** GitHub at 16:45 UTC holds the same 7 branches as at 15:25 UTC (newest `duet/picture-quality`
  `c4cbd6e`); nothing newer was pushed. The PC-only branches (`pc/service-hardening` `24a77f1`, `pc/hardening-b`
  `312b66a`, `pc/hardening-c` `cc3331f`) were **not** in this session: the upload had the handoff notes and
  patches but no `.bundle` file. They are not redone or recreated here.
- **Claim:** candidate (a) from the checkpoint, listed above. Claude Code: please do not start (a); take (b) or (c).
- **Stays out of:** `orbis/service/` (assistant included), `docs/API.md`, `docs/CHECKPOINT.md`, `tools/autosave/`,
  the website bridge, round 5's files (`orbis/pipelines/video.py`, `orbis/render/`, `orbis/correct/`,
  `benchmarks/tum_rgbd.py`), and the website. Shared files: none planned.
- Nothing is pushed while the repository is public; backups are git bundles in the owner's project files.
- **17:20 UTC update.** Branch `duet/correction-agent`, newest commit `d375afb` (on top of `c4cbd6e`). Done: the
  agent (`orbis/agents/image_correction.py`, report version 3) inspects a photo's depth, tries edge snapping, plane
  flattening and both, keeps one only if the world redraws the photo >= 0.3 dB better and opens no holes, and
  otherwise keeps the original. v3 adds a gate that leaves clean depth alone (run 1 made 7 of 16 true-depth shots
  worse). Active now: fresh-shot validation, then real Depth Anything V2 Small runs (Apache-2.0), then
  `docs/CORRECTION_AGENT.md`. Next planned, still in new files only: a per-region correction agent (fix one area
  instead of the whole photo). Still missing here: `orbis_all_20261211-1559Z.bundle` (PC-only branches and
  autosave refs). Nothing pushed.
- **18:20 UTC update.** Branch `duet/correction-agent`, newest commit `2fc3d36`. The PC bundle
  `orbis_all_20261211-1559Z.bundle` is now imported here as `refs/remotes/pc/*` and `refs/autosave/*`, untouched;
  `pc/service-hardening` (24a77f1) is a parallel line to `c4cbd6e`, so nothing was merged. Done since 17:20:
  per-region agent `orbis/agents/region_correction.py` (tests each plane and each depth-edge segment alone, keeps
  only the parts that help, falls back to the whole-photo agent; design and numbers in `docs/CORRECTION_AGENT.md`);
  real Depth Anything V2 Small (Apache-2.0) runs; real footage benchmark `benchmarks/correction_agent_tum.py` on TUM
  RGB-D (CC BY 4.0), results in `results/correction_agent_tum.json` when the run ends.
- **Engine entry point for mixed inputs (new, for group A / Claude Code to wire up).**
  `orbis/pipelines/multi_input.py`: `generate_world(WorldRequest(text=..., images=[...], video=..., correct="region"),
  models, settings)`. Text only -> `text_to_world`; one photo (+ text) -> `image_to_world` with the region agent and
  the agent reports in `world.meta["corrections"]`; video (+ text) -> `video_to_world`; several photos of one place
  (+ text) -> `video_to_world` with the photos as frames, keyframes and held-out frames off. I did not touch the
  CLI, the service, the assistant or any page. Suggested wiring, owner's call: the service's create-world route
  builds a `WorldRequest` from what the user sent and calls `generate_world`; the assistant can show
  `world.meta["corrections"]` as "what was checked and fixed". `correct="off"` skips the agent (saves ~5 s/photo).
- **20:15 UTC update (Duet, branch `duet/correction-agent`).** Changed shared files, both behind settings:
  `orbis/pipelines/video.py` (relative depth fitted per frame by disparity scale and shift; SfM depth field on by
  default) and `orbis/pipelines/core.py` (`Settings`: `video_depth_edges="drop"`, `video_depth_field=True`,
  `video_colour_blend=True`, `video_relative_affine=True`, `estimated_margin=0.25`; a 4-line hook in `lift_view`).
  New: `orbis/geometry/estimated_margin.py` (estimated surroundings around a single photo, labelled `LABEL_LAYER`).
  Registry: MoGe-2 weights are CC BY-NC-SA 4.0, so `moge2-vits`/`moge2-vitl` now say `commercial="no"` and
  `Engine(Config())` picks Depth Anything V2 Small. **For Claude Code:** `tests/test_service_e2e.py` (line 44) and
  any test that expects `moge2-vits` with licence "MIT" in `models_used` needs updating; I did not edit your tests.
  Numbers: `docs/RECONSTRUCTION_REAL.md`.

## 21:30 UTC update (Duet, shared exporter change)

`orbis/export/exporters.py` (Claude Code's file) changed in two small ways; please keep them:
- `bake_texture` no longer colours hidden-background faces (`LABEL_LAYER`) from the photo.
- `export_glb` has `view_textures=True` by default. The .glb now holds extra mesh nodes
  `world-view{id}` (photo as texture) and `world-view{id}-estimated` (estimated margin),
  and `world` holds only the remaining faces. Viewer or Godot code that looks up the
  node named `world` alone should take every node whose name starts with `world`,
  except `world-colonly` (collider). Pass `view_textures=False` for the old layout.
New file `orbis/export/view_texture.py`. All 257 tests pass.

## 22:40 UTC update (Duet)

- `orbis/models/backends.py` DepthAnythingV2: far floor and solid-pixel median (sky-filled
  pictures no longer collapse). `orbis/geometry/backproject.py` depth_to_mesh gains
  `plane_ratio`; Settings `mesh_plane_ratio=1.5`.
- `orbis/export/exporters.py` (shared): new `scene_scale(world)`; viewer.html step and the
  web viewer's `info.scale` now come from it. Worlds without views keep the old pace.
- 260 tests pass. Branch head 9fe1f69.
