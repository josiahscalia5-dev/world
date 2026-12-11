# Orbis vs World Labs Marble and Atlas (Claude Duet, Dec 11 2026)

Honest status first: **no direct side-by-side test has been run.** World Labs' tools use paid API credits, and
the owner asked for no spending. Everything below compares Orbis's own measured results with what World Labs
has published. Orbis numbers come from synthetic test rooms (benchmarks/video_scenarios.py), on CPU, with the
small MoGe-2 ViT-S depth model. Since Dec 11 round 4 there are also real-footage numbers on TUM RGB-D (real
hand-held video with true depth and camera path; DUET_CHANGES §12), labelled "real" below.

## What World Labs has published

- **Marble** (public since Nov 12, 2025): makes persistent 3D worlds from text, one image, several images, a
  short video plus photos, or a rough 3D layout (Chisel). Exports Gaussian splats, collider meshes and
  high-quality meshes, and renders video. Edits worlds (remove, swap, restyle), expands regions, combines
  worlds (Composer). **No accuracy benchmark or paper published for Marble** that we could find.
- **Atlas** (early access since Sept 1, 2026; API docs list images2PosedRGBD, atlasGenerate, atlasChisel,
  posedImages2Splats, splats2Mesh): poses images and estimates depth, generates new viewpoints and camera-path
  video, makes masked edits consistent across views, reconstructs splats and meshes. Video is not a direct
  input: frames are selected from a walkthrough. Published by World Labs, unverified by anyone else, no paper or
  evaluation code: an absolute-relative point-map error of 25.3 averaged over seven datasets (posed Pi3X 28.7),
  Tanks and Temples 42.4, and rater preferences for camera control.
- Atlas's docs say depth is an estimate, that it "invents areas outside the original images", and that
  geometry or appearance errors can carry into later requests.

The Atlas numbers use different datasets and a different metric (point maps) from Orbis's tests, so **they
cannot be put side by side with Orbis's numbers.**

## Feature by feature

Ratings are out of 10 and given only where there is measured evidence. "No evidence" means a score would be a
guess.

| Feature | Orbis (measured) | Marble / Atlas (published) | Rating |
|---|---|---|---|
| Video reconstruction accuracy, real footage | TUM RGB-D (3 indoor clips): camera path 0.8-2 cm, depth AbsRel 4-6 %, size 1-10 % off; fast motion loses up to 6 of 22 frames | No numbers on TUM published that we found | No direct comparison |
| Video reconstruction accuracy | Clean, flicker, blur, cut clips: camera path 3-6 mm off, depth 5 % off. HUD clip 3 % with the lens check. Cartoon and low-texture clips 2-3 cm and 10-12 %. Real-world size 1.4-2.4x off. | Atlas: 25.3 point-map AbsRel on its own 7-dataset average; Marble: none | Orbis on synthetic clips: 7/10. Real footage, and World Labs: no evidence |
| Realism | Held-out views 22-31 dB PSNR on synthetic clips; only what the video saw | Marble fills and expands unseen areas, video enhancement; no numbers | No evidence (World Labs very likely ahead) |
| Geometry | F-score at 10 cm 0.20-0.75 (cartoon 0.20, clean 0.34, HUD 0.75); TSDF mesh | High-quality meshes and collider meshes; no numbers | No evidence for a comparison |
| Textures | Colours from video frames, exposure flicker divided out | Splats as the highest-fidelity format; no numbers | No evidence |
| Lighting | Baked into the colours; no relighting | Not described as relightable either; enhancement adds motion | No evidence |
| Correction agents | Measures its own errors per world (SfM quality report, outlier filter, overlay masks, exposure gains, keyframes, cut detection, lens check, depth corrections) and logs each fix | Masked edits and expansion; Atlas warns errors carry over; no automatic accuracy check described | Orbis ahead on self-checking (qualitative) |
| Cost and openness | Free, CPU, MIT/Apache parts | Paid credits, closed | Orbis ahead |
| Text/image to world | Image pipeline: about 37 dB from the photo's own view, gaps 25-30 cm away | Marble's core strength | World Labs ahead (qualitative) |

## Where Orbis is ahead

1. Measures and reports its own accuracy; every world carries its errors and the fixes applied.
2. Handles game and edited footage on purpose: HUDs, letterbox bars, cuts, flicker, blur, pauses.
3. Free, CPU-only, open-licensed, runs on the owner's own hardware.

## Where Orbis is behind

1. Anything the camera never saw stays empty; Marble and Atlas generate it.
2. Realism and splat sharpness: Orbis fuses depth maps; it does not train splats against the frames.
3. Editing (remove, swap, restyle, expand, combine) does not exist for video worlds.
4. Real-world size: 1.4-2.4x off on synthetic renders, but within 1-10 % on real TUM RGB-D footage (Dec 11
   round 4: Sim(3) scale 0.98-1.10 on 3 clips), so the synthetic error looks like a rendering artefact.
5. Real footage: measured since Dec 11 round 4 on 3 TUM RGB-D clips (DUET_CHANGES §12): camera path 0.8-2 cm
   off, depth 4-6 % off, novel views 12-16 dB PSNR (colour is the weak point). Not yet measured: outdoor,
   reflective, AI-generated and animated real clips (no free ground truth found yet).

## Free plan to catch up (in priority order)

1. **Real test footage, scored.** Build a small free set: public-domain or self-shot phone walkthroughs, a
   screen recording of a free game, and an AI-generated clip, each with a COLMAP-from-all-frames reference.
   Score Orbis the same way as the synthetic suite. Without this, every claim stays unproven. (CPU, a day.)
2. **Make the lens check safe and default.** Implausible-lens rejection is in (FOV 15-125 deg); next, run the
   lens check on all 9 clips and turn it on by default if nothing regresses. It took the HUD clip from 18 % to
   3 % depth error. (CPU, hours.)
3. **Train the splats against the frames.** A few hundred steps of photometric optimisation of the fused
   Gaussians on the captured frames, scored on held-out views. Free code exists (gsplat, Apache-2.0) and runs on
   the owner's GPU; a slow CPU path for small worlds. Main lever for realism and textures.
4. **Fill unseen areas.** Free inpainting/outpainting (diffusion models under OpenRAIL-M or Apache-2.0) on the
   rendered holes, then lift the filled pixels with the depth model, always marked as invented. Needed to match
   Marble's "explorable everywhere".
5. **Fix real-world size.** Use the depth model's metric scale across all frames with a robust consensus and
   a known-object check (doors, people), instead of the per-clip median.
6. **Cartoon and low-texture tracking.** Better fallback tracking (dense flow with depth, longer windows) to get
   the 2-3 cm camera error under 1 cm.
7. **Larger depth model on the owner's PC GPU.** docs/REAL_MODEL_TESTS.md already has the steps (MoGe-2 ViT-L);
   free when Claude Code runs it there.
8. **Direct comparison, later and only with the owner's yes.** One Marble/Atlas world from the same clip would
   cost World Labs credits; not done.

## Sources

- World Labs, "Marble, our frontier multimodal world model, is available to everyone starting today",
  https://www.worldlabs.ai/blog/marble-world-model
- World Labs Atlas docs, https://docs.atlas.worldlabs.ai/how-to-use-atlas.md
- Implicator, on the Atlas launch and its published numbers,
  https://www.implicator.ai/world-labs-atlas-withholds-paper-price-partners/
- Orbis results: results/video_suite_moge_vits_cpu.json, results/video_suite_lenscheck_4clips_moge_vits_cpu.json,
  results/image_accuracy_moge_vits_cpu.json, ORBIS_HANDOFF.md
