# ORBIS_HANDOFF.md — resume Orbis in any new Claude Duet, Claude Code or AI session

Maintained by Claude Duet. Updated at every checkpoint (`scripts/duet_checkpoint.sh`). Read this first, then
`docs/COORDINATION.md` (who owns what), `docs/AI_HANDOFF_BRIEF.md` (owner rules, product, architecture),
`docs/CHECKPOINT.md` (Claude Code's latest state and FIX FIRST list), `DUET_CHANGES.md` (Duet's work in detail)
and `docs/STATUS.md` (full history and results).

Last updated: 2026-12-11 14:45 UTC (round 5 in progress on `duet/picture-quality`; see "Round 5" at the end, read it first).

## 1. Where the code is (branches)

| Branch | Owner | State |
|---|---|---|
| `claude/practical-tesla-d2761u` | main line (repo HEAD) | 9f23f2f. Nothing merges here without the owner's approval. |
| `sync/pc-latest` | Claude Code (owner's PC) | 995a362, newest PC work |
| `integration/duet-ef22c63` | Claude Code | e8d3ffe: PC work + Duet round 1, merged for compatibility testing |
| `duet/job-service-lighting` | Claude Duet | ef22c63: round 1 (job service, lighting, navigation, bundles) |
| `duet/picture-quality` | Claude Duet | **active (round 5)**, from 444fe52. Picture quality: colour blending, CPU splat refinement, real-footage A/B. |
| `duet/precision-inspect` | Claude Duet | round 2-4, finished at 444fe52. Based on e8d3ffe. Round 2: Precision AI (see §3). Latest commit: see `git log -1` or `CHECKPOINTS.log` in the backup folder. |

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

Round 3 (`duet/precision-inspect`, Dec 11 00:50-01:10 UTC, fresh session):
- Hugging Face check: still refused in this fresh session at 00:50 and again at 01:04 UTC, after the owner added the
  official Hugging Face download domains. Exact error: `curl: (56) CONNECT tunnel failed, response 403`; the agent
  proxy reports `huggingface.co:443 — connect_rejected, HTTP 403 (this session's network settings don't allow
  this host)`. Blocked domain: `huggingface.co` (the first host any download touches; the weights' CDN hosts were
  never reached). **At 01:07 UTC it started working in this same session** (no restart needed). Weights now
  cached here: MoGe-2 ViT-S and Depth Anything V2 Small (229 MB in ~/.cache/huggingface; lost with the container).
- ✅ **First real-model results** (CPU): image accuracy with MoGe-2 ViT-S and DA-V2 Small, and the full 9-scenario
  video suite with MoGe-2 ViT-S: all 9 make a world, pose error < 3 cm. Tables in `docs/REAL_MODEL_TESTS.md`
  §3-§4; JSON in `results/*_cpu.json`. Neither depth correction meets the decision rule, so both stay off.
- ✅ Scoring fix: `benchmarks/video_metrics.py` takes rotation-only worlds' scale from depth (`scale_from`).
- ✅ `docs/REAL_MODEL_TESTS.md`: exact models (repo, license, size, RAM), setup and the three tests (video suite,
  image accuracy, one real photo) with pass bars, Duet's numbers to compare and a decision rule. Written for
  Claude Code on the owner's PC, also usable by a Duet session that can reach huggingface.co.
- ✅🧪 `benchmarks/image_accuracy.py`: image-to-world accuracy against truth: source view, 4 held-out cameras
  (scored only where the photo saw the surface), depth AbsRel, object-edge band error, floor flatness, streak share.
  Models: `oracle`, `soft` (simulated monocular errors), and real `moge` / `moge-l` / `dav2` (scaled to truth).
  Results: `results/image_accuracy_oracle.json`, `results/image_accuracy_soft_sim.json`.
- 🧪 `orbis/correct/depth_planes.py` (`Settings.depth_plane_flatten`, off by default): RANSAC planes, near-plane
  pixels pulled onto them. Simulated: floor 11% flatter (3.24 -> 2.88 cm RMS), depth AbsRel 6% better, held-out
  PSNR -0.2 dB.
- 🧪 `orbis/correct/depth_edges.py` (`Settings.depth_edge_snap`, off by default): soft depth edges snapped to colour
  edges. Clear win on a toy edge, neutral to slightly worse on the textured simulated rooms. Keep off until the
  real-model A/B (REAL_MODEL_TESTS §4) says otherwise.
- Tests: `tests/test_depth_refine.py` (6). Full suite **219 passed, 1 skipped, 0 failed** (106 s).
- Tools in this session: GitHub, Serena, Claude Security, PR review toolkit, Context7 plugins and the HF connector
  are present; Semgrep Guardian is installed but cannot sign in from here (its hook reports "not logged in"), so the
  pre-push secret check is the checkpoint script's own.

## 4. Test results (real runs, this environment)

- 2026-12-11 01:08 UTC, round 3: **219 passed, 1 skipped, 0 failed** in 106 s.
- 2026-12-11 01:33 UTC, after the scoring fix: **219 passed, 1 skipped, 0 failed** in 105 s.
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
2. Real-model follow-ups (CPU runs done, see REAL_MODEL_TESTS §3-§4): hud overlay leaking into depth (AbsRel
   0.18); cel / lowtex pose error 2-3 cm; MoGe metric scale 1.4-2.4x off on synthetic renders (needs a scale
   reference); GPU ViT-L and real photos on the PC (Claude Code, REAL_MODEL_TESTS §2-§5).
3. Image reconstruction accuracy, next steps: an automatic correction agent that runs `orbis.inspect` on the
   image world and picks corrections per photo (no-reference signals: streak share, floor flatness, source-view
   score); held-out-view scoring of real photos via a small second-photo or video benchmark.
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
python -m pytest -q                                       # expect 234 passed, 1 skipped (Dec 11 04:40 UTC)
cat ORBIS_HANDOFF.md DUET_CHANGES.md docs/COORDINATION.md docs/CHECKPOINT.md
scripts/duet_checkpoint.sh "what you did"                 # commit + secret check + push + backup
```

## Round 3b (Claude Duet, Dec 11 02:20 UTC): overlays and lens

- `orbis/correct/overlay_depth.py` (new, default on via `VideoPrep.overlay_depth`): the depth model is given the
  frame with letterbox bars cropped and HUD pixels inpainted. HUD clip, MoGe-2 S CPU: AbsRel 0.1785 -> 0.1509.
- Root cause of the remaining HUD error: COLMAP's focal was 8.5 % short (313 vs 343 px). With the true focal
  AbsRel is 0.043. `run_sfm(..., focal=f)` now accepts a fixed focal.
- `orbis/correct/lens_check.py` (new, opt-in `VideoPrep(lens_check=True)`, suite flag `--lens-check`): reruns SfM
  at 0.9x and 1.1x the focal (plus a parabola point), keeps the focal whose depth maps disagree least across
  frames, only with a >= 5 % gain. HUD: focal 320 -> 352, AbsRel 0.1785 -> 0.0325, F@10 0.090 -> 0.753, held-out
  PSNR 22.52 -> 25.55. Clean: focal kept, metrics unchanged. Cost: about 2x run time.
- Open: the cel clip in the same run got an absurd SfM focal (29.7 px) and a broken world (AbsRel 0.95); the
  lens check could not help because both reruns failed. Next: reject implausible focals (FOV outside ~20-120
  deg) as SfM failure so the fallback tracker takes over. Lens check stays opt-in until that is fixed.
- Tests: 228 passed, 1 skipped (new: tests/test_overlay_depth.py, tests/test_lens_check.py).
- `benchmarks/compare_video.py`: before/after picture of one scenario under two VideoPrep settings.

## Round 3c (Claude Duet, Dec 11 02:40 UTC)

- `run_sfm` now rejects a model whose focal means a field of view outside 15-125 deg (`FOV_PLAUSIBLE`) as an
  SfM failure, so the fallback tracker takes over. The broken cel run (focal 29.7 px, AbsRel 0.95) was a rare
  COLMAP result; a rerun used the fallback and matched the baseline (ATE 0.0277, AbsRel 0.0989). Tests:
  tests/test_sfm_fov.py.
- Paid Hugging Face Job (owner approved, cap about $4): refused with 402 Payment Required (account josdois is
  not PRO and has no Jobs billing). No job exists, nothing billed. Do not retry without a new yes.
- docs/COMPETITIVE_COMPARISON.md: Orbis vs World Labs Marble and Atlas, from Orbis test results and World Labs'
  public material; no side-by-side test (would cost World Labs credits). Includes a free, prioritised plan.
- Semgrep Guardian plugin cannot sign in from the Duet cloud box (its service is not reachable), and its hook
  now intermittently blocks Edit/Write calls. Secret checks still run in scripts/duet_checkpoint.sh.
- Next: lens check on all 9 clips (default on if nothing regresses), then before/after pictures
  (benchmarks/compare_video.py).

## Round 3d (Claude Duet, Dec 11 03:05 UTC)

- Lens check forced on all 9 clips (results/video_suite_lenscheck_forced_all9_moge_vits_cpu.json): HUD AbsRel
  0.1785 -> 0.0464; moving_object picked a wrong focal (335 -> 369 px, true 343) and got worse (0.063 -> 0.133);
  the rest unchanged within run-to-run noise (COLMAP is not deterministic: exposure and blur_dup moved
  0.053 -> 0.028 and 0.080 -> 0.064 with the focal kept, so single runs differ by that much).
- Tuned: `LensCheck.min_gain` 0.05 -> 0.10 (HUD gains 15-18 %, the wrong pick 6.5 %). `VideoPrep.lens_check`
  is now None = automatic: on only when an overlay/letterbox covers > 5 % of the frame (only the HUD clip in
  the suite). Suite flags: --lens-check (force on), --no-lens-check (off).
- Before/after picture (default pipeline vs overlay_depth=0, lens_check=0) on the HUD clip, two held-out
  views: /mnt/project-files/orbis-duet/compare/hud_before_after.png (not in the repo). Metrics
  (results/compare_hud_before_after.json): AbsRel 0.176 -> 0.034, F@10 0.093 -> 0.590, chamfer accuracy
  0.348 -> 0.087 m. Caveat: tuned on these same synthetic clips; needs real footage.
- Tests: 230 passed, 1 skipped.

## Round 4 (started 2026-12-11 03:35 UTC): real-world validation
- Plan: score Orbis on TUM RGB-D (real handheld RGB-D video, true camera path and depth per frame, CC BY 4.0; depth PNG / 5000 = metres, poses in groundtruth.txt), then four-panel pictures (reference, initial, improved, remaining error).
- Network: cvg.cit.tum.de and webshare.cvg.cit.tum.de (where downloads redirect) are allowed (owner, 03:35 and 03:43 UTC); webshare started working at ~03:50 in the same session.
- Done (fresh session, 03:41-04:20 UTC): `benchmarks/tum_rgbd.py` (loader, scorer, four-panel pictures from true cameras no run used), false-cut fix `video_prep.same_scene`, results for fr1_xyz, fr1_desk, fr2_desk_with_person in DUET_CHANGES §12 and `results/tum/`; pictures in the backup folder `compare/tum_*.png`. 234 passed.
- Backups: the clone is shallow, so the checkpoint bundle from 04:20 on is incremental on top of dad430c; the full bundle up to dad430c is kept as `duet-precision-inspect-upto-dad430c.bundle` (restore that first, then fetch the newer bundle). GitHub has everything.
- Next: real A/B of `depth_edge_snap` / `depth_plane_flatten` on the 3 clips; lost frames on fast motion (fr1_desk); fr2_desk_with_person window that contains the person; novel-view colour.
- Other real sets checked: Tanks and Temples (license grant: non-commercial research only), Bonn RGB-D Dynamic (no license stated): both left out.
- Next weakness queued meanwhile: lens check picked a wrong focal on the moving_object clip when forced on (AbsRel 0.063 -> 0.133).

## Round 4 session end (2026-12-11 04:45 UTC): exactly where things stand

The owner paused at the daily allowance and will continue from another account. Everything below is committed and
pushed; nothing is left unsaved except scratch data that can be regenerated (TUM downloads, pickled worlds).

**Done this session:** see DUET_CHANGES §12 (TUM RGB-D real-footage benchmark, false scene-cut fix) and §13
(picture quality, in progress).

**In progress when it stopped (DUET_CHANGES §13):**
1. Edge A/B: `Settings.video_depth_edges` ("off" default, "snap", "drop") is wired into `video_to_world`. Done:
   fr1_xyz and fr1_desk with "drop" (depth error -0.6 points, small holes). Not run: fr2 "drop", all "snap",
   synthetic regression (`python -I benchmarks/run_video_suite.py --prep`). Script: scripts/diag_round4/run_ab.sh.
2. Picture quality: held-out-frame PSNR/SSIM measured on fr1_xyz (16.6 dB / 0.547). Visibility-aware multi-view
   colour blending (`blend_colours` in scripts/diag_round4/colour_exp.py) gives SSIM +0.02; not yet moved into
   `orbis/pipelines/video.py`.

**Highest-priority next steps (owner's 04:27 message: sharp textures, accurate colour, clean edges, held-out
angles, keep depth accuracy):**
1. Add held-out-frame PSNR / SSIM (SfM poses, the world's "holdout" views) to `benchmarks/tum_rgbd.py` output,
   next to the true-camera novel views, so every change is scored on picture quality.
2. Move multi-view colour blending into the video fusion (behind a setting), score on all 3 clips + synthetic.
3. Splat optimisation against the photos on CPU (colour, opacity, scale, small position moves) with a small
   pure-PyTorch differentiable splat renderer (gsplat is Apache-2.0 but needs CUDA; Inria 3DGS is not allowed).
   Start with colour + opacity only at half resolution; held-out frames must improve, depth metrics must not drop.
4. Edge band: fill "drop" holes (drop only pixels another frame covers), then finish the A/B.
5. fr1_desk registration varies between runs (23/24 vs 16/24): fix the COLMAP seed / threads and recheck.
6. Lens check on moving-object clips (forced on: AbsRel 0.063 -> 0.133).
7. More real footage: fr2_desk_with_person window with the person; other freely licensed sets (check licence).

**Restore the environment (CPU box):**
```
git clone -b duet/precision-inspect https://github.com/josiahscalia5-dev/world && cd world
python -m venv venv && . venv/bin/activate
pip install torch transformers pycolmap scipy numba scikit-image opencv-python-headless trimesh xatlas \
    fast-simplification PyYAML imageio numpy Pillow pytest
pip install --no-deps -r <(grep -E "^(moge|pipeline|utils3d)" requirements-lock.txt) && pip install -e . --no-deps
python -m pytest -q                       # 234 passed, 1 skipped
# TUM data (CC BY 4.0), e.g. fr1_xyz:
#   https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_xyz.tgz  (redirects to webshare.cvg.cit.tum.de)
python -I benchmarks/tum_rgbd.py <extracted sequence folder> --seconds 10 --out x.png
```
Exact package versions of the last Duet venv: backup folder `duet-venv-pip-freeze.txt`. MoGe weights (Ruicheng/moge-2-vits-normal) download from Hugging Face on first use.
Coordination: Claude Code's overlap check still waits on its `sync/pc-latest` branch; avoid its areas (docs/COORDINATION.md).

## Round 5 (Claude Duet, 2026-12-11 from 13:00 UTC): picture quality. READ THIS FIRST

Branch **`duet/picture-quality`** (from `duet/precision-inspect` 444fe52). Pushed and checked with `git ls-remote`
at every checkpoint. Backup outside git: `/mnt/project-files/orbis-engine/` (incremental git bundle on top of
444fe52, before/after pictures in `compare/`). Claude Code was paused until 11:10 ET; its newest work
(`pc/service-hardening`, API security, 45 tests) is **not on GitHub** and was not touched or redone here.

GitHub at 13:00 UTC: main 9f23f2f, sync/pc-latest 995a362, integration/duet-ef22c63 e8d3ffe,
duet/job-service-lighting ef22c63, duet/precision-inspect 444fe52, design/homepage-r3 838f763. Repo is public.

**Done (tests: full suite 244 passed, 1 skipped = 234 before + 10 new):**
- ✅🧪 `orbis/correct/colour_blend.py` + `Settings.video_colour_blend` (off by default): each fused splat's colour
  is a visibility-checked (depth test), outlier-rejecting, 1/z^2 and sharpness-weighted mean over every captured
  frame that sees it. Tests: `tests/test_colour_blend.py` (5).
- ✅🧪 `orbis/render/splat_torch.py`: pure-PyTorch differentiable EWA splat renderer, CPU, matches
  `orbis.geometry.raster.render_gaussians` (mean abs diff ~2e-6). ~1.3 s per 240x180 render+backward for 280k
  splats on 4 cores.
- ✅🧪 `orbis/render/refine.py` `refine_splats`: optimises colour, opacity and size (positions optional, bounded)
  against the captured photos with L1 + SSIM and per-frame exposure, ignoring pixels no photo trusts (HUD,
  letterbox, permanent sky); **kept only if held-out PSNR rises and SSIM
  holds**, scored with the production renderer on views it never trained on. Tests: `tests/test_splat_refine.py` (5).
- 🧪 Benchmarks: `benchmarks/picture_quality_ab.py` (video suite, real COLMAP, simulated noisy frames and soft
  depth), `benchmarks/tum_picture_quality.py` (TUM real footage, Kinect depth as geometry input, shared SfM).
  Both variants of an A/B reuse one SfM solution so only colour/splats differ.
- ✅🧪 **Results, full table in `DUET_CHANGES.md` §14** (held-out frame vs clean reference, geometry unchanged):
  synthetic clean 27.9 -> 34.0 dB, exposure 20.7 -> 23.6, blur/duplicates 28.1 -> 33.3, HUD 13.5 -> 14.8, moving
  object 21.3 -> 24.2; SSIM up in all five. **Real footage** TUM fr1_xyz: held-out real photos 17.7 -> 19.2 dB,
  SSIM 0.52 -> 0.65; far-off novel views 14.1 -> 13.9 dB (not helped yet, honest). Pictures in the backup folder
  `compare/round5_final/`.

**Found:**
- **MoGe-2 weights relicensed (Hugging Face, 2026-12-11 05:27 UTC):** `Ruicheng/moge-2-vit*-normal` were emptied
  and moved to `microsoft/moge-2-vit*-normal` under **CC BY-NC-SA 4.0 (non-commercial)**. The engine registry
  still lists moge2 as MIT/commercial. Under the owner's licence rule new downloads are not allowed. Owner decides;
  the allowed fallback already in the registry is Depth Anything V2 Small (Apache-2.0). Not changed yet.
- Hugging Face file downloads need `cas-server.xethub.hf.co` (asked the owner to allow it, 13:15 UTC).
- `download.pytorch.org` is blocked; torch came from PyPI (bundles unused CUDA libraries).

**In progress:** nothing running. Benchmarks must run one at a time (two at once oversubscribe the 4 cores).

**Next:** wire `refine_splats` into `video_to_world` behind `Settings.video_splat_refine` (iterations, 0 = off);
make far-off novel views improve too (held-out set at the path ends, size/opacity regulariser); try position refinement (`lr_mean`) with the depth check; edge "drop" hole
fill; COLMAP determinism (fr1_desk 23/24 vs 16/24 registered).

**Resume (CPU box):** as in §9 above, plus `pip install torch scipy numba scikit-image opencv-python-headless
trimesh xatlas fast-simplification pycolmap PyYAML imageio Pillow pytest transformers huggingface_hub
safetensors && pip install -e . --no-deps`; TUM data from cvg.cit.tum.de (CC BY 4.0).
