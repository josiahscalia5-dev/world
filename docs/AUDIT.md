# Audit: models, licenses, hardware, implementation methods

Audit date: 2026-12-10. **This is an engineering audit, not legal advice.** Before
commercial launch, have counsel review every license marked "review".

## How the data was collected

- **Model licenses**: read from the Hugging Face Hub API (`/api/models/<id>`, the
  `cardData.license` field the authors declare) and, where noted, from the model card or
  LICENSE file itself. Parameter counts come from the same API (`safetensors.total`).
- **Code licenses**: read from the repositories' root `LICENSE` files (shallow clones), or
  from PyPI / npm package metadata.
- **Hardware figures** marked *measured* were measured in this repository's dev container:
  4-core Intel Xeon @ 2.3 GHz (AVX-512, AMX-BF16), 15 GiB RAM, **no GPU**, PyTorch 2.15 CPU.
  Figures marked *reported* come from the project's README or third-party write-ups and
  were not reproduced here.

## 1. The reference systems

| System | What it is | Can we use it? |
|---|---|---|
| World Labs **Marble** | Commercial hosted world generator (text/image/pano/multi-view/video → Gaussian splats + meshes); World API launched Jan 2026 (reported). | Paid service. Benchmark target only. |
| World Labs **Atlas** | Announced Sept 2026 (reported, secondary sources): camera-controlled video, reconstruction, 3D output. Limited access. | Paid. A World Labs Atlas MCP connector is attached to this session; its task tools consume paid credits, so **none were called**. |
| **Matrix-3D** (Skywork) | Text/image → panorama → panoramic video (Wan2.1-based) → 3DGS via LRM or optimization; depth via MoGe. | Code: **MIT** (LICENSE). Weights card: **MIT**. **But** the text→panorama stage is a LoRA on **FLUX.1-dev** (README), which is non-commercial. VRAM (reported): 16 GB minimum, 40–60 GB for 480p/720p video, 80 GB for PanoLRM, 62 GB single-GPU mode. Not runnable on CPU. |
| **WorldGen** (ZiYang-xie) | Text/image → panorama (FLUX.1-dev) → depth → Gaussian splats / mesh. | Code: **Apache-2.0** (LICENSE). README requires accepting **FLUX.1-dev** (non-commercial). Needs 10–24 GB VRAM (reported). |
| **WorldGen** (Meta Reality Labs, arXiv 2511.16825) | Text → procedural layout → reference image → image-to-3D → object decomposition. | Paper only. No official code found. Its *method* is a good blueprint. |
| **SuperSplat** (PlayCanvas) | Web Gaussian-splat editor. | **MIT** (LICENSE). Our `.ply` output targets it. |

**Main takeaway:** the open "world generators" are thin chains of
*panorama/image generator → monocular geometry → splat/mesh*. The
commercially blocking piece in both is FLUX.1-dev. This engine keeps that same chain but
behind replaceable interfaces, using only commercially usable components by default.

## 2. Model audit

`commercial` = license allows commercial use (possibly with conditions); `NC` = non-commercial.

### Geometry (depth / point maps / poses)

| Model | License | Params | Hardware | Decision |
|---|---|---|---|---|
| **MoGe-2 ViT-S (normal)** `Ruicheng/moge-2-vits-normal` | **MIT** (card + code LICENSE) | 35.1 M | *measured*: 4.1 s (res-level 5) / 6.6 s (level 9) per 640×426 image on 4 CPU cores | **Default geometry backend.** Metric depth, intrinsics (FOV), normals, and a validity mask (sky/∞). |
| MoGe-2 ViT-L (normal) | MIT | ~330 M | GPU recommended | GPU-tier upgrade, same interface. |
| **Depth Anything V2 Small** | **Apache-2.0** | 24.8 M | *measured*: 0.25 s / image on CPU | **Fast fallback.** Gives relative disparity only, so it is used with known geometry or alignment. |
| Depth Anything V2 Base / Large | CC-BY-NC-4.0 | 97 M / 335 M | — | **Excluded (NC).** |
| DA-V2 Metric Indoor/Outdoor Small | *no license declared*; fine-tuned on Hypersim / VKITTI2 | 24.8 M | — | **Excluded (unclear).** |
| Depth Anything 3 SMALL / BASE | **Apache-2.0** | 34 M / 135 M | Package pins `numpy<2` and `xformers`, so it does not install on Python 3.13 as packaged | Candidate for multi-view poses + depth. Needs a vendored loader. |
| DA3 METRIC-LARGE | Apache-2.0 | 334 M | GPU recommended | Candidate. |
| DA3 LARGE / NESTED-GIANT | CC-BY-NC-4.0 | 411 M / 1.69 B | — | Excluded (NC). |
| Apple Depth Pro | apple-amlr (research-only) | 952 M | — | Excluded. |
| VGGT-1B | CC-BY-NC-4.0 | 1.26 B | — | Excluded. |
| VGGT-1B-Commercial | custom "vggt-aup-license", manually gated | 1.26 B | GPU | Review. Possible later upgrade for video-to-world. |
| MapAnything (apache variant) | **Apache-2.0** | 1.23 B | GPU | **Best candidate** for GPU-tier multi-view reconstruction. |
| π³ (Pi3) | BSD-2-Clause | 959 M | GPU | Candidate. |
| ZoeDepth NYU-KITTI | MIT | 345 M | CPU ok | Alternative. |
| DUSt3R / MASt3R | CC BY-NC-SA (known) | — | — | Excluded. |

### Image generation / inpainting

| Model | License | Params | Hardware | Decision |
|---|---|---|---|---|
| **Dreamshaper-8 LCM** `Lykon/dreamshaper-8-lcm` | **CreativeML OpenRAIL-M** (commercial use allowed with use-based restrictions) | 0.86 B UNet | *measured*: **8.0 s** per 512² image, 4 steps, bf16, 4 CPU cores (19.5 s in fp32) | **Default text-to-image.** |
| **Dreamshaper-8 Inpainting** + LCM-LoRA SD1.5 | OpenRAIL-M + OpenRAIL++ | 0.86 B | CPU feasible (see benchmarks) | **Default inpainter** for world expansion and editing. |
| SD 1.5 / SD 1.5 inpainting | CreativeML OpenRAIL-M | 0.86 B | CPU feasible | Alternative. |
| LCM_Dreamshaper_v7 | MIT (card) | 0.86 B | CPU feasible | Alternative. |
| FLUX.1-schnell | **Apache-2.0** | 11.9 B | ~24 GB in bf16; does not fit 15 GB RAM | **GPU-tier upgrade** (commercially clean). |
| FLUX.1-dev | non-commercial | 11.9 B | — | **Excluded.** This is what Matrix-3D and WorldGen use. |
| Z-Image-Turbo | Apache-2.0 | 6.2 B | GPU | GPU-tier candidate. |
| Qwen-Image | Apache-2.0 | 20.4 B | big GPU | GPU-tier candidate. |
| Sana 600M / Sana-Sprint 0.6B | Apache-2.0 (card) | 0.6 B | CPU-possible | Candidate. Check the LICENSE file before use (earlier Sana weights shipped under an NVIDIA NC license). |
| PixArt-Σ 512 | OpenRAIL++ | 0.6 B + T5-XXL | T5 is heavy | Candidate. |
| SD-Turbo / SD 3.5 Medium | Stability AI Community License (free commercial use under US$1 M annual revenue) | 0.87 B / 2.5 B | — | Allowed only under the revenue cap. Off by default. |
| SDXL-Turbo | Stability NC community | 2.6 B | — | Excluded. |

### Video / world models (for future camera-controlled generation)

| Model | License | Notes |
|---|---|---|
| Wan2.1-T2V-1.3B / Wan2.2-TI2V-5B | **Apache-2.0** | Matrix-3D's video backbone. The best commercially clean base for a panoramic/camera-controlled video stage. Needs a GPU (≥8–24 GB). |
| CogVideoX-2b | Apache-2.0 | Alternative. |
| Matrix-Game 2.0 | MIT | Interactive world model. GPU. |
| NVIDIA Lyra / GEN3C | NVIDIA Open Model License (card: "ready for commercial use"; terminates if you circumvent guardrails) | Review. GPU-heavy. |
| HunyuanWorld 1.0 / Mirror / Voyager, Hunyuan3D-2.1 | Tencent community licenses: territory **excludes EU, UK, South Korea**, plus MAU caps (reported) | **Excluded by default** (deployment region unknown). |
| FlashWorld | CC-BY-NC-SA-4.0 | Excluded. |
| LTX-Video | custom ("other") | Review. |
| TRELLIS / TRELLIS.2-4B | MIT | Object-level image-to-3D, useful for object insertion. GPU. |

### Perception / scoring

| Model | License | Use |
|---|---|---|
| **CLIPSeg rd64-refined** | **Apache-2.0** (150 M, CPU) | Text-prompted masks for editing ("remove the sofa"). |
| **SigLIP base-patch16-224** | **Apache-2.0** (203 M, CPU) | Text↔image alignment score in QC. |
| OpenAI CLIP ViT-B/32 | MIT code, but the card says *"any deployed use case … is out of scope"* | **Not used** in production QC. SigLIP replaces it. |
| LAION CLIP ViT-B/32 | MIT | Alternative scorer. |
| SAM 2.1 hiera-tiny / Grounding-DINO tiny | Apache-2.0 | Upgrade for precise edit masks. |
| OneFormer ADE20k | MIT | Semantic labels. |
| SegFormer (NVIDIA), Mask2Former | "other" | Excluded pending review. |
| big-LaMa | Apache-2.0 (card) | Fast non-diffusion inpainting option. |
| Qwen2.5-0.5B / 1.5B-Instruct | Apache-2.0 | Optional local LLM for scene planning. |

## 3. Library / tool audit

| Component | License | Use here |
|---|---|---|
| PyTorch, torchvision | BSD-3 | Runtime |
| diffusers, transformers, accelerate, safetensors | Apache-2.0 | Model execution |
| numba | BSD-2 | Our CPU rasterizer and splat renderer |
| OpenCV (headless) | Apache-2.0 | Image ops, video I/O |
| scikit-image, SciPy, NumPy | BSD | Marching cubes, metrics |
| trimesh | MIT | Mesh I/O, GLB export |
| xatlas (python) | MIT | UV unwrapping |
| fast-simplification | MIT | Quadric decimation |
| pycolmap | BSD-3 | Structure-from-motion for video-to-world |
| gsplat (nerfstudio) | Apache-2.0 (LICENSE) | GPU-tier splat optimization. CUDA-only, so **not available here.** |
| Original 3DGS (Inria) | Gaussian-Splatting License (non-commercial) | **Not used.** We write our own renderer; gsplat is the commercial-clean GPU path. |
| Spark (`@sparkjsdev/spark`, World Labs) | MIT (LICENSE) | Browser splat viewer |
| SuperSplat / splat-transform / supersplat-viewer | MIT | Editing / format conversion of our `.ply` |
| three.js, PlayCanvas engine | MIT | Viewer / engine |
| Infinigen (Princeton) | BSD-3 (LICENSE) | Future: procedural synthetic training data with perfect ground truth |
| Blender / `bpy` 5.3.1 (Python 3.13 wheel exists) | GPL-3 | Run only as a **separate process** (export, conversion) so the core stays non-GPL. Its output files are not GPL. |
| Open3D | MIT | Optional |
| plyfile | GPL-3 | **Avoided.** We ship our own PLY writer. |
| pymeshlab | GPL-3 | Avoided in core |
| pymeshfix | AGPL-3 | **Avoided** |
| imageio-ffmpeg | BSD-2 (wrapper; bundled ffmpeg binary is LGPL/GPL) | MP4 previews. Use a system ffmpeg in production. |
| Playwright + Chromium (preinstalled in the cloud session) | Apache-2.0 / BSD-3 | Design tools only (`design/tools/*.js`): screenshots of the website mock-ups. Not shipped. |

**Design mock-ups (website concepts in `design/`).** The fonts load from Google Fonts. All are SIL Open Font
License 1.1, which allows commercial use and embedding:
- Jost (round 1);
- Albert Sans (concept 1);
- Fraunces and Figtree (concept 2).

The gallery images are first views generated by our own pipeline with Dreamshaper-8 LCM (CreativeML OpenRAIL-M:
commercial use allowed, use restrictions passed on). No third-party photos, logos or brand assets are used in
the concepts. The owner's reference screenshots of other websites are kept out of the repository.

## 4. Hardware tiers

| Tier | What runs | Status |
|---|---|---|
| **CPU (this container)** | MoGe-2-S, DA-V2-S, Dreamshaper-8 LCM t2i/inpaint at 512², CLIPSeg, SigLIP, pycolmap, numba renderers, TSDF | **Implemented and tested here.** |
| Consumer GPU 12–24 GB | Same, plus MoGe-2-L, FLUX.1-schnell (offloaded), gsplat optimization, Wan2.2-5B | Interfaces exist; **not tested** (no GPU available). |
| Datacenter GPU 40–80 GB | Matrix-3D-class panoramic video + LRM, MapAnything, custom training | Roadmap. Needs your authorization to rent compute. |

## 5. Implementation method chosen for the proof of concept

All of the following run on CPU with commercially usable weights:

1. **Text → keyframe image**: Dreamshaper-8 LCM (4 steps, bf16).
2. **Image → geometry**: MoGe-2 gives metric depth, FOV, normals and a sky mask. The result is
   lifted to a discontinuity-aware mesh and to surface-aligned 3D Gaussians.
3. **World expansion**: render the current world from a new camera. Inpaint the disoccluded
   holes with Dreamshaper-8-inpainting + LCM-LoRA. Re-estimate depth with the camera FOV
   fixed. Robustly align the new depth to the rendered depth, and blend the boundary
   residual with a harmonic fill so seams don't crack. Then fuse only the new pixels.
   Spatial memory (a voxel map with free-space carving) picks the next view that reveals
   the most unknown space.
4. **Video → world**: frames → pycolmap SfM (poses + sparse points) → MoGe depth per frame
   with the known FOV → per-frame scale fitted to the SfM points → TSDF fusion → mesh +
   Gaussians.
5. **Editing**: text-prompted (CLIPSeg) or box-selected removal, transform, recolor and
   insertion. Removed regions can be regenerated with the expansion inpainter.
6. **QC**: reprojection PSNR/SSIM at source views, novel-view coverage, mesh topology
   statistics, floater ratio, SigLIP text alignment, and ground-truth benchmarks on
   procedural scenes.
7. **Export**: 3DGS `.ply` (SuperSplat/Spark compatible), `.splat`, textured `.glb`
   (Unity / Unreal / Godot / Blender), `.obj`, camera paths JSON, and a Godot `.tscn` scene.
