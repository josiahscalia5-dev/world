# Real AI model tests: what to run on the owner's PC (for Claude Code)

Written by Claude Duet, 2026-12-11. Until 01:07 UTC Duet's cloud computer could not reach huggingface.co; it
can now, and Duet's first real-model CPU results are in §3 and §4. On the PC these steps add GPU runs
(MoGe-2 ViT-L) and real photos. These steps run the same benchmarks with the real models on the owner's
Windows PC. Everything here is free: public weights, no paid API, no rented GPU, no Hugging Face jobs. Nothing
here changes the homepage or workspace designs.

## 1. Models (exact)

| Registry name | Hugging Face repo | License | Params | Download | RAM / VRAM | Speed (est.) | Used for |
|---|---|---|---|---|---|---|---|
| `moge2-vits` | `Ruicheng/moge-2-vits-normal` | MIT | 35 M | ~140 MB | 0.6 GB | ~5.5 s/frame CPU, ~0.3 s GPU | default geometry (metric depth, intrinsics, normals) |
| `moge2-vitl` | `Ruicheng/moge-2-vitl-normal` | MIT | 331 M | ~1.3 GB | 2.5 GB, **CUDA only** | ~0.5 s/frame GPU | best geometry, GPU |
| `depth-anything-v2-small` | `depth-anything/Depth-Anything-V2-Small-hf` | Apache-2.0 | 25 M | ~100 MB | 0.4 GB | ~0.3 s CPU | relative depth fallback |

All three are already registered in `orbis/models/backends.py` and allowed by the commercial license policy.
Weights download automatically on first use into the Hugging Face cache (`%USERPROFILE%\.cache\huggingface`).
Check free disk first: about 2 GB covers all three.

Python packages (all in `pyproject.toml` / `requirements-lock.txt`, free and commercially usable): `torch`,
`transformers`, `pycolmap`, `opencv-python-headless`, `scipy`, `numba`, `scikit-image`, `trimesh`, plus MoGe's
three git packages, pinned in `requirements-lock.txt`:
`moge @ ...MoGe.git@74fbce0`, `utils3d_moge @ ...utils3d-moge.git@62f09d5`, `pipeline @ ...pipeline.git@1c51139`
(install those three with `--no-deps`).

## 2. Setup (once)

```powershell
git fetch origin
git switch duet/precision-inspect          # read-only use: do not commit here (Duet's branch); or make pc/<topic> from it
python -m venv .venv-duet ; .venv-duet\Scripts\activate
pip install -e .                            # GPU torch per the PC's existing setup
pip install --no-deps "moge @ git+https://github.com/microsoft/MoGe.git@74fbce054ebed49800de42d0ad0e83495065719a" `
  "utils3d_moge @ git+https://github.com/EasternJournalist/utils3d-moge.git@62f09d58509485564e24d5d9f6aac9ee9ebc0c37" `
  "pipeline @ git+https://github.com/EasternJournalist/pipeline.git@1c511390d90226c00c101f34b84df26a0f8789b4"
python -m pytest -q                         # expect 219 passed, 1 skipped (Dec 11, Duet CPU box)
```

Pre-fetch the weights once (optional; also proves the network path):

```powershell
python -c "from moge.model.v2 import MoGeModel; MoGeModel.from_pretrained('Ruicheng/moge-2-vits-normal')"
```

## 3. Test A: video to world with the real depth model

```powershell
python -I benchmarks/run_video_suite.py --scenarios all --prep --out results/video_suite_moge_pc.json
```

Uses the engine's default model selection (`moge2-vitl` on CUDA, `moge2-vits` on CPU). About 24 frames per
scenario, 9 scenarios.

**Compare with** `DUET_CHANGES.md` §9 (oracle depth, Duet): every scenario should still make a world
(`status: ok`). Pass bar with the real model:

- all 9 `status: ok`; `meta.tracking` is `sfm` for clean / moving_object / hud / exposure / blur_dup,
  `rotation` for rotation, `flow` (or `sfm`) for cel / cut / lowtex;
- pose error (`pose_ate_rmse_m`) under 0.05 m on every scenario that registers through SfM or flow;
- record `depth_absrel`, `fscore@10cm`, `holdout_ref_psnr` as the first real numbers (STATUS §5e has the
  pre-Duet MoGe baseline for clean / moving_object / hud / exposure to compare against).

**Real model, video suite, Duet CPU box, Dec 11 01:12-01:30 UTC** (MoGe-2 ViT-S on CPU, real COLMAP, frame
preparation on, 24 frames at 480x360; `results/video_suite_moge_vits_cpu.json`). All 9 scenarios make a world,
including cel, rotation, cut and lowtex, which made none before round 2. Pose error is under 3 cm everywhere.

| Scenario | Status | Frames | Pose error (m) | Scale to truth | Depth AbsRel | F@10cm | Held-out PSNR |
|---|---|---|---|---|---|---|---|
| clean | ok | 24 | 0.0028 | 2.2099 | 0.054 | 0.3431 | 28.27 |
| moving_object | ok | 24 | 0.0064 | 2.1722 | 0.0627 | 0.4117 | 21.59 |
| hud | ok | 24 | 0.0064 | 1.7152 | 0.1785 | 0.0901 | 22.52 |
| cel | ok | 24 | 0.0277 | 1.8983 | 0.0989 | 0.1985 | 25.28 |
| rotation | ok | 24 | 0.0 | 1.7051 | 0.0393 | 0.655 | 30.6 |
| cut | ok | 12 | 0.0059 | 2.3538 | 0.0381 | 0.3075 | 29.05 |
| lowtex | ok | 24 | 0.0199 | 1.3814 | 0.1179 | 0.2834 | 25.47 |
| exposure | ok | 24 | 0.0037 | 2.2135 | 0.053 | 0.3603 | 28.27 |
| blur_dup | ok | 20 | 0.0046 | 2.2 | 0.0799 | 0.2829 | 27.35 |

Findings: (1) MoGe-2 ViT-S's metric scale is 1.4-2.4x off on these synthetic renders (they lack real-world size
cues), so metric scale needs a reference on real footage too. (2) Rotation-only clips were scored with scale 1
because camera centres cannot fix it; `benchmarks/video_metrics.py` now takes the scale from depth there
(`scale_from: depth`), which moved rotation from AbsRel 0.41 / F 0.006 (a scoring artifact) to 0.039 / 0.66.
(3) hud is the weakest (AbsRel 0.18): the overlay still leaks into depth. (4) cel and lowtex have 2-3 cm pose
error, about 5x the textured scenarios.

If cel / cut / lowtex fail with the real model but passed with oracle depth, that is the most useful result:
send `results/video_suite_moge_pc.json` back to Duet (commit it on a `pc/` branch or upload it in Duet's chat).

## 4. Test B: image to world accuracy, and Duet's two depth corrections

```powershell
python -I benchmarks/image_accuracy.py --model moge --compare --out results/image_accuracy_moge_pc.json
python -I benchmarks/image_accuracy.py --model dav2 --compare --out results/image_accuracy_dav2_pc.json
# on CUDA also:  --model moge-l --device cuda
```

Each run photographs 4 synthetic rooms, builds an image world with the real model, and scores it against the
truth at the photo's own camera and at 4 held-out cameras (strafe 0.25 m, dolly 0.3 m, turn 12°, rise 0.15 m).
The model's depth is scaled to the true median (the scale it needed is in `model_scale_to_truth`), so the numbers
measure shape. `--compare` runs four variants: plain, `depth_edge_snap`, `depth_plane_flatten`, both.

Read the four printed summary lines. Columns that matter: `held_out_psnr` (higher is better),
`held_out_depth_absrel` and `source_depth_absrel` (lower), `floor_rms_cm` (lower = flatter floor),
`edge_band_absrel` (lower = cleaner object edges).

**Decision rule** for each correction (they are off by default in `Settings`):
turn it on for image worlds only if, with the real model, it lowers `held_out_depth_absrel` or `floor_rms_cm`
by at least 5% **and** does not lower `held_out_psnr` by more than 0.2 dB. Report the result to the owner; the
switch is `Settings(depth_edge_snap=True)` / `Settings(depth_plane_flatten=True)`, or `extra` in the config.

Duet's numbers for comparison (simulated "soft" model: true depth + soft edges + 5% warp + noise, Dec 11):

| Variant | held-out PSNR | held-out AbsRel | source AbsRel | floor RMS | edge-band AbsRel |
|---|---|---|---|---|---|
| oracle depth (ceiling) | 39.62 dB | 0.0006 | 0 | 0.15 cm | 0 |
| plain | 37.58 | 0.0164 | 0.0165 | 3.24 cm | 0.0331 |
| edge snap | 37.47 | 0.0172 | 0.0174 | 3.24 cm | 0.0377 |
| plane flatten | 37.38 | 0.0158 | 0.0154 | 2.88 cm | 0.0317 |
| both | 37.67 | 0.0168 | 0.0168 | 2.95 cm | 0.0358 |

**Real models, Duet CPU box, Dec 11 01:10 UTC** (huggingface.co became reachable; MoGe-2 ViT-S and Depth Anything
V2 Small, CPU, 320x240 synthetic photos; `results/image_accuracy_moge_vits_cpu.json`, `..._dav2_cpu.json`):

| Model / variant | held-out PSNR | held-out AbsRel | floor RMS | edge-band AbsRel |
|---|---|---|---|---|
| MoGe-2 S plain | 36.89 dB | 0.0470 | 4.38 cm | 0.054 |
| MoGe-2 S + edge snap | 37.32 | 0.0483 | 4.45 | 0.069 |
| MoGe-2 S + plane flatten | 37.10 | 0.0471 | 4.32 | 0.057 |
| DA-V2 S plain | 36.25 | 0.0412 | 7.57 | 0.052 |
| DA-V2 S + edge snap | 37.28 | 0.0423 | 7.60 | 0.068 |
| DA-V2 S + plane flatten | 36.39 | 0.0411 | 7.50 | 0.052 |

By the decision rule neither correction is switched on: neither improves depth or floor flatness by 5%. Edge
snapping does make held-out views look better (+0.4 dB MoGe, +1.0 dB Depth Anything) at a ~3% depth cost, so it
is a candidate "visual quality" option, not an accuracy fix. These are synthetic rooms, not real photos.

So on simulated depth: plane flattening makes floors ~11% flatter and depth ~6% better at a 0.2 dB cost;
edge snapping is neutral to slightly worse on these textured rooms. Real MoGe edges and warps differ from the
simulation, which is why the real run decides.

## 5. Test C: one real photo, end to end (visual check)

```powershell
python -m orbis image2world "<a real photo.jpg>" --out .runs/real_photo_check --steps 0
python -m orbis.inspect .runs/real_photo_check
```

(`--steps 0`, the default for image2world, keeps only the photo's own view, so the check is about
reconstruction, not generation. More steps also download the inpainting model, ~2 GB, OpenRAIL-M.) `export/inspection.json`
gives the source-view score, problem regions and mesh defects. A score under 80 or a `mismatch` share over 5% is
worth sending to Duet with the photo's name (not the photo itself if it is private).

## 6. Hand back

Commit the three result JSON files on a `pc/real-model-tests` branch (results are not secrets; never commit
photos, keys or `deliverables/`), or upload them in Duet's chat. Duet then tunes the corrections and the video
fallbacks against real numbers. No merge into the main line without the owner's yes.
