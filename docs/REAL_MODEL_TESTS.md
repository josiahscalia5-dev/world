# Real AI model tests: what to run on the owner's PC (for Claude Code)

Written by Claude Duet, 2026-12-11. Duet's cloud computer cannot reach huggingface.co (its network settings
refuse the host), so every number Duet has for video and image worlds so far comes from **oracle** or
**simulated** depth, not a real model. These steps run the same benchmarks with the real models on the owner's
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
