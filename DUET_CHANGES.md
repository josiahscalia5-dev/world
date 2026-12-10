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
