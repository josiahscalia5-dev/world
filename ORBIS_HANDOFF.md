# ORBIS_HANDOFF.md — resume Orbis in any new Claude Duet, Claude Code or AI session

Maintained by Claude Duet. Updated at every checkpoint (`scripts/duet_checkpoint.sh`). Read this first, then
`docs/COORDINATION.md` (who owns what), `docs/AI_HANDOFF_BRIEF.md` (owner rules, product, architecture),
`docs/CHECKPOINT.md` (Claude Code's latest state and FIX FIRST list), `DUET_CHANGES.md` (Duet's work in detail)
and `docs/STATUS.md` (full history and results).

Last updated: 2026-12-11 00:15 UTC.

## 1. Where the code is (branches)

| Branch | Owner | State |
|---|---|---|
| `claude/practical-tesla-d2761u` | main line (repo HEAD) | 9f23f2f. Nothing merges here without the owner's approval. |
| `sync/pc-latest` | Claude Code (owner's PC) | 995a362, newest PC work |
| `integration/duet-ef22c63` | Claude Code | e8d3ffe: PC work + Duet round 1, merged for compatibility testing |
| `duet/job-service-lighting` | Claude Duet | ef22c63: round 1 (job service, lighting, navigation, bundles) |
| `duet/precision-inspect` | Claude Duet | **active**. Based on e8d3ffe. Round 2: Precision AI (see §3). Latest commit: see `git log -1` or `CHECKPOINTS.log` in the backup folder. |

Rules: Duet works only on `duet/<topic>`, Claude Code on `pc/<topic>` or its own branches. No agent commits to the
other's branch. No merge into the main line, no force-push, no history rewrite. Pull requests only when the owner
asks.

## 2. Who owns what (from docs/COORDINATION.md)

- **Claude Code:** the official engine API (`orbis/service/`, `python -m orbis serve`, `docs/API.md`), security
  fixes, assistant routing, membership infrastructure and financial safeguards, Emergent website integration.
  Do not build a competing API.
- **Claude Duet:** `orbis/lighting/`, `orbis/navigation/`, `orbis/bundle/`, `orbis/postprocess.py`,
  `orbis/inspect/`, `orbis/correct/`, and first claim on pipelines / geometry / QC work (video V3, image
  reconstruction accuracy), heavy CPU runs, viewer walk mode with the nav grid (proposed).
- **Shared files** (`orbis/cli.py`, `orbis/orchestrator.py`, `orbis/export/exporters.py`, `pyproject.toml`,
  `README.md`, `docs/STATUS.md`): small separate "shared: ..." commits, one claim holder at a time.
- `orbis/jobservice/` (Duet's round 1 job service): owner's decision; recommendation is to retire it and keep one API.
- Homepage and workspace page: the owner builds them in Emergent.sh. No agent redesigns them.

## 3. Duet's work so far (honesty labels: ✅ working and tested, 🧪 experimental, ❌ not implemented)

Round 1 (in `integration/duet-ef22c63`): ✅ job service (now `orbis/jobservice/`), ✅ lighting estimation + lit
GLB, ✅ navigation grid with A* paths, ✅ `.orbisworld` bundles with SHA-256 manifest, ✅ post-processing hook.

Round 2 (`duet/precision-inspect`):
- ✅ Lighting: no key light on low-coverage (<30% of sphere) or weak-key worlds; `confidence` field. (COORDINATION finding 1)
- ✅ Bundles: damaged / truncated / non-zip files raise `BundleError`. (finding 4)
- ✅🧪 Visual accuracy inspection, `orbis/inspect/`, `python -m orbis.inspect <job> [--fix]`: per-tile source-view
  fidelity (missing / colour / blur / artifact / mismatch with pixel boxes), mesh defects (floaters, depth streaks,
  holes, degenerate faces, tilt), panorama defects (seam, empty area, flat poles). Writes `export/inspection.json`.
  Runs in post-processing (report only).
- ✅🧪 Geometry corrections, `orbis/correct/`: remove degenerate / streaks / floaters, fill small holes, level
  floor (rotation reported; applied only on request). Writes `mesh_corrected.npz` + `corrections.json`; the
  original mesh is never overwritten. Known limit: ~5% of a far grazing floor can be flagged as streaks.
- ✅🧪 Camera-tracking quality (`orbis.inspect.sfm`) + outlier filter, wired into `video_to_world` (`meta.sfm_quality`).
- ✅🧪 Rotation-only video fallback (`orbis/pipelines/rotation_track.py`): turning-in-place clips now make a world
  (`meta.rotation_only`).
- ✅🧪 Flow + depth fallback tracker (`orbis/pipelines/flow_track.py`): cel, low-texture and cut clips now make a
  world; all 9 suite scenarios pass with real COLMAP and oracle depth (`meta.tracking` = sfm / rotation / flow).
- ✅🧪 `video_to_worlds`: one world per scene of a cut video (`VideoPrep.segment` picks one).
- Real MoGe-2 test: packages installed (moge, utils3d_moge, pipeline, pinned from requirements-lock); weights
  download from huggingface.co was still refused on Dec 11 00:40 and 00:46 UTC, after the owner allowed the host;
  the change most likely reaches only a new session. To resume: in a new session, install the three packages
  from requirements-lock.txt (--no-deps), then run the 9-scenario suite with real MoGe-2 ViT-S
  (`python benchmarks/run_video_suite.py --scenarios cel,rotation,cut,lowtex --prep`) and compare with
  DUET_CHANGES §9.
- ✅ Checkpoint + backup script `scripts/duet_checkpoint.sh` and this file.

## 4. Test results (real runs, this environment)

- 2026-12-11 00:35 UTC, after the flow fallback: **212 passed, 1 skipped, 0 failed** in 112 s.
- 2026-12-11 00:25 UTC, after the rotation fallback: 205 passed, 1 skipped, 0 failed in 100 s.
- 2026-12-11 00:12 UTC, `duet/precision-inspect`, full suite `python -m pytest -q`: **194 passed, 1 skipped, 0
  failed** in 97 s (CPU only, after PyTorch was installed).
- Earlier the same day without PyTorch: 154 passed, 4 failed (all needed torch).

## 5. Environment and installed packages (Duet cloud computer)

CPU-only Linux, 4 cores, 15 GB RAM, about 50 GB free disk, Python 3.13, no GPU.
Installed with the owner's approval, all free and commercially usable, all already listed in `pyproject.toml`:
torch 2.15.0 (official PyPI build; it bundles unused CUDA libraries, ~8 GB on disk), transformers 5.27.0,
pycolmap 4.2.1, scipy 1.18.1, numba 0.68.1, scikit-image 0.26.0, opencv-python-headless, trimesh 5.2.4,
xatlas 0.0.11, fast-simplification, PyYAML 6.0.3, imageio 2.38.2, numpy 2.5.3, Pillow 13.
Not installed yet: diffusers, accelerate, peft, torchvision. No AI model weights downloaded yet.
To recreate: `pip install -e .` on the PC (GPU), or the list above on a CPU box.

## 6. Owner rules that bind every session

- No purchases, paid APIs, GPU rental or credit-spending tools (World Labs, fal.ai, Tripo, Hugging Face jobs or
  sandboxes) without the owner's explicit yes for that action. `SpendGuard` (`orbis/budget.py`) is fail-closed;
  never weaken it.
- Free, commercially usable packages may be installed without asking each time (owner, 2026-12-11). Check RAM
  and disk before large model downloads. Record new dependencies in `docs/AUDIT.md`.
- Licenses: MIT / Apache-2.0 / BSD / OpenRAIL-M only. No FLUX.1-dev, Inria 3DGS, HunyuanWorld, DUSt3R/MASt3R,
  VGGT-1B; no GPL/AGPL linking.
- The repo is public: never commit credentials, keys, private data, `deliverables/`, reference screenshots or
  transcripts.
- Honesty labels on every capability; never present unverified numbers as real.
- Preserve progress: extend, don't rewrite; never lower quality gates.
- Don't launch or delegate to other Claude Code or Cowork sessions unless the owner asks.

## 7. Open work, in priority order (Duet)

1. **Video V3 robust reconstruction** (AI_HANDOFF_BRIEF §3.4): cel, rotation, cut and low-texture clips make no
   world today. Done: SfM quality report, rotation-only fallback, flow + depth fallback (all 9 scenarios make a
   world with oracle depth), one world per scene of a cut video. Next: the same run with the real depth model. 🧪
2. Image reconstruction accuracy: use `orbis.inspect` against held-out views; feed corrections into the pipeline.
3. Real model test on CPU (depth model via transformers) once weights are checked for license, size and RAM.
4. Viewer walk mode using `navgrid.json` (proposed for Duet).
5. COORDINATION finding 2 (Windows process tree in `orbis/jobservice/`): only if the owner keeps that service.

Claude Code's open list: `docs/CHECKPOINT.md` "FIX FIRST" (CSRF / DNS rebinding in the engine API, assistant
routing, viewer paths, Windows delete / lock / orphans), membership and financial safeguards.

## 8. Backups and checkpoints

- Git: every checkpoint is a commit pushed to `origin/duet/precision-inspect`.
- Outside git (owner's project files): `/mnt/project-files/orbis-duet/` holds `duet-precision-inspect.bundle`
  (git bundle, restore with `git fetch <bundle> duet/precision-inspect`), `duet-precision-inspect-source.tar.gz`
  (downloadable source snapshot), copies of this file and `DUET_CHANGES.md`, and `CHECKPOINTS.log`.
- Cadence: a Duet session runs only while it is working, so there is no background timer. Checkpoints run at
  every milestone and at least every few steps of work (closest reliable stand-in for "every five minutes").

## 9. How to resume (any session)

```
git fetch origin && git switch duet/precision-inspect   # or start a new duet/<topic> from it
python -m pytest -q                                       # expect 194 passed, 1 skipped
cat ORBIS_HANDOFF.md DUET_CHANGES.md docs/COORDINATION.md docs/CHECKPOINT.md
scripts/duet_checkpoint.sh "what you did"                 # commit + secret check + push + backup
```
