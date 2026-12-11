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

## Branches (2026-12-10, evening)

| Branch | Where | What | State |
|---|---|---|---|
| `claude/practical-tesla-d2761u` | GitHub | main: last engine commit `9f23f2f` (session 3) | unchanged |
| `design/homepage-r3` | GitHub | homepage round 3 setup `838f763` | paused: the owner designs in Emergent.sh |
| `duet/job-service-lighting` | GitHub | Duet: job service, lighting, navigation, bundles, `ef22c63` | reviewed and tested on Windows |
| `sync/pc-latest` | this PC only | Claude Code: design-branch work plus the engine service, assistant and splat-viewer export, `c153656` | not pushed: the repo is public |
| `integration/duet-ef22c63` | this PC only | `sync/pc-latest` with Duet's branch merged, for compatibility testing | **waiting for the owner's approval** |

Duet's branch is on the public GitHub repo, so anyone can read that code today. Making the repo private stops that.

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

