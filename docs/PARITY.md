# Orbis vs World Labs Marble and Atlas: capability parity

Last updated 2026-12-10 (session 3). ✅ = working and tested here · 🧪 = implemented, experimental or only partly
tested · ❌ = not implemented.

**Sources.** World Labs' public documentation, read on 2026-12-10. Reading docs is free; no World Labs tool or API
was called.
- Marble: <https://docs.worldlabs.ai/> (export, specs, compose, expand, pano-edit, record, discontinuation pages).
- Atlas: <https://docs.atlas.worldlabs.ai/how-to-use-atlas.md> and its task pages.

**Context.** The discontinuation page says: "Marble and the Marble API (World API) will be discontinued on
January 8, 2027." Atlas is described as "a separate product with its own accounts, API keys, and documentation."

**The honest headline.**
- Orbis covers most of Marble's *workflow* (inputs, expansion, editing, exports, viewer) on a free CPU.
- It does **not** match Marble's *generation quality*. Marble runs large trained world models on GPUs and
  optimizes about 2M splats per world.
- Orbis lifts per-view monocular depth (MoGe-2 ViT-S) under SD-1.5 inpainting, with no photometric optimization.
  Measured results are in [STATUS.md](STATUS.md) §5.

## 1. Marble features

| Marble feature | Orbis | Status | Gap / notes |
|---|---|---|---|
| Text → world | `orbis text2world` | ✅ | complete-sphere planner; quality far below Marble |
| Single image → world | `orbis image2world` | ✅ | |
| Multiple images with front/back/left/right placement | — | ❌ | video/SfM path takes image sequences, not directional sets |
| 360° panorama → world | — | ❌ | feasible on CPU: split into posed perspective views, then the existing lift and fuse |
| Video → world (clips < 100 MB) | `orbis video2world` | 🧪 | synthetic benchmark only: F@10cm 0.355, pose error 2.8 mm |
| 3D structure / blockout ("Chisel") → world | — | ❌ | needs depth-conditioned generation (e.g. ControlNet-depth; license audit first) |
| Expand (click a boundary; Marble: no up/down) | `expand_view`, `complete_world` | ✅ | Orbis also expands up and down: floor, ceiling and poles |
| Pano edit (select a region, describe the change) | `orbis edit --op regenerate` | 🧪 | select by text (CLIPSeg) or 3D box; demo not yet run |
| Variations | seeds | 🧪 | new seed = new world; no "variation of this world" mode |
| Compose several worlds (position/rotate/scale) | — | ❌ | single-asset `insert_mesh` exists; multi-world compose is easy to add |
| Splat removal brush | `orbis edit --op remove` | 🧪 | box or text selection, no brush UI |
| Record: keyframed camera → MP4 | `orbis render-path` | 🧪 | preset paths (look-around, dolly, orbit); no keyframe editor |
| Export splats: SPZ / PLY, ~2M and ~500k | PLY, `.splat` | 🧪 | PLY and .splat ✅ (3.1M unoptimized); SPZ ❌; no 500k tier (web export thins) |
| Export collider mesh GLB (100–200k triangles) | GLB collider | ✅ | 20k-face collider: coarser than Marble's |
| Export HQ mesh GLB (~600k textured / ~1M vertex colours) | textured GLB | ✅ | 200k faces, texture coverage 0.64, 10 MB |
| Export 360 panorama (2560×1280 PNG) | — | ❌ | easy: equirectangular render from the origin |
| Engine/DCC integration (Spark, Unreal, Unity, Blender, Houdini) | GLB, PLY, Godot `.tscn` | 🧪 | the Godot scene file is written but not yet opened in Godot; the others go through GLB/PLY and are untested in those tools |
| Web viewer, share link | own WebGL2 splat viewer + three.js GLB mode | ✅ | verified in headless Chromium; publishing as an artifact is pending |
| VR link | — | ❌ | WebXR not implemented |
| Persistent world memory | spatial memory saved with the world | ✅ | Marble documents no equivalent |
| Cost | free, local CPU | ✅ | spend guard fail-closed |

## 2. Atlas developer tasks

| Atlas task | What it does (docs) | Orbis equivalent | Status |
|---|---|---|---|
| images2PosedRGBD | 1–64 images → cameras, metric depth (EXR), confidence | `video_to_world` front end: COLMAP SfM + MoGe-2 per frame, scale fit | 🧪 |
| atlasGenerate | posed RGB-D context + target cameras → novel views (and depth); camera path → video | `expand_view`: render the world, inpaint the holes, MoGe depth, align, fuse | 🧪 (single-view inpainting, not a multi-view model) |
| atlasChisel | multi-view masked inpainting with cameras | edit `regenerate`: per-view inpaint + fuse | 🧪 |
| posedImages2Splats | posed RGB-D → splats (SPZ, several counts) | `gaussians_from_rgbd` + fusion | 🧪 (no optimization) |
| splats2Mesh | splats → mesh | depth → mesh (per view) and TSDF (video) | ✅ |
| atlasTextToImage | text → image | Dreamshaper-8-LCM | ✅ |
| atlasComposePrompt | prompt composition | keyword + SigLIP planner, surface-specific prompts | 🧪 |

## 3. Remaining capabilities, in priority order

Free on this CPU:
1. Equirectangular 360° panorama export (2560×1280), matching Marble's export.
2. Panorama → world input (posed perspective split, then the existing pipeline).
3. Multi-image input with directional placement (front/back/left/right → yaw), with expansion filling the gaps.
4. SPZ export (Niantic's open format; check the license of any reference code before porting it).
5. Multi-world composition with per-world transforms; a keyframed camera path file for `render-path`.
6. WebXR mode in the web viewer.
7. A second splat tier (~500k) and a denser collider (100–200k triangles).

Needs the owner's approval (GPU rental or large downloads):
8. Photometric splat optimization (gsplat, Apache-2.0) to close the visual-quality gap.
9. Depth-conditioned generation for blockout input (ControlNet-depth for SD-1.5; license audit).
10. A permissively licensed multi-view or panorama world model, or our own trained one (Infinigen BSD data).
