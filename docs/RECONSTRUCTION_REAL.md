# Real-footage reconstruction accuracy (Duet, second account, 2026-12-11)

All numbers are measured on real TUM RGB-D footage (CC BY 4.0) with Depth Anything V2 Small (Apache-2.0), the
engine's commercial default depth model. Held-out frames are real photos the world was not built from.

## What causes the error on real footage (`benchmarks/real_error_budget.py`)

Single photos, 12 real frames each from three sequences:

* About half of a new view 1 to 2 s away is scenery the photo never saw. That dominates what a user sees.
* With the true Kinect depth in place of the model, held-out PSNR rises only 0.1 dB on the fast, blurred fr1 clips
  and 1.8 dB on the slower fr3 office clip: depth matters, but less than unseen areas and camera blur.
* Fitting brightness per colour channel adds about 1.9 dB: much of the remaining gap is the real camera's auto
  exposure between frames, not a fault of the world.
* The 3 px band around depth edges is about 2.3 dB worse than the rest, even with true depth.

Tried and dropped: recolouring the edge band from its own side (`edge_colour`) made real views 0.2 to 0.3 dB
worse, because real frames carry the same soft edges. The photo correction agents stay available but off by
default for real photos (no measurable gain, 12 to 42 s extra per photo).

## Video worlds: the fix (`orbis/pipelines/video.py`, `orbis/pipelines/core.py`)

1. **Licence.** MoGe-2 weights are CC BY-NC-SA 4.0 (model card and README), so the registry marks them
   `commercial="no"` and commercial mode uses Depth Anything V2 Small.
2. **Relative depth per frame.** Depth Anything gives depth only up to scale *and shift* of disparity. Frames were
   aligned to the SfM points with one depth scale, so every frame kept its own warp and fusion smeared them.
   Now both are fitted per frame (`video_relative_affine`, default on).
3. **SfM depth field + edge drop + colour blend** made default (`video_depth_field`, `video_depth_edges="drop"`,
   `video_colour_blend`).

`benchmarks/tum_picture_quality.py --depth model --refine 0`, 24 frames:

| video | settings | held-out PSNR | novel-view PSNR | depth error (median) | points within 10% |
|---|---|---|---|---|---|
| fr3 office, 20 s | before | 11.30 | 11.94 | 11.4% | 45% |
| | + per-frame scale and shift | 13.51 | 13.39 | 5.0% | 72% |
| | + depth field + edge drop | 14.50 | 14.52 | 2.6% | 84% |
| | + colour blend (new default) | 14.73 | 14.69 | 2.6% | 84% |
| fr1 desk, 10 s | before | 11.36 | 10.54 | 12.7% | 39% |
| | + per-frame scale and shift | 13.63 | 12.26 | 3.6% | 83% |
| | new defaults | 15.29 | 13.08 | 2.9% | 87% |

Build time did not go up (office: 33.8 s before, 25.0 s after, same SfM).

Explorable before/after worlds (splats, textured GLB, web viewer) and a fly-through recording beside the real
frames: `benchmarks/real_video_showcase.py`; results in `results/real/`.

## Single photos: estimated surroundings (`orbis/geometry/estimated_margin.py`, on by default)

A single photo shows nothing outside its frame, so on real TUM photos 42% of a new view 1-3 s along the real
camera path was area the photo never saw, and 43% of that rendered black. `estimated_margin=0.25` adds a margin of a
quarter of the long side around the frame. The photo's main planes (RANSAC: floor, walls, table tops) continue
outwards, other surfaces continue at the depth of the nearest observed pixel (smoothed), and the colour is the photo
mirrored outwards and blurred more with distance. The margin is built at half resolution and labelled
`LABEL_LAYER` (estimated), with its face count in `world.meta["estimated"]`. Planning and generative completion
already treat that label as not yet known, so a generated view replaces it.

| 12 real TUM photos, DA-V2 Small | off | on |
|---|---|---|
| PSNR on pixels the photo saw (exposure matched) | 19.90 | 19.89 |
| full-frame PSNR of the new view (exposure matched) | 13.36 | 15.67 |
| unseen area covered | 57% | 88% |
| time per photo (CPU) | 1.7 s | 3.0 s |

AI-made cinematic scenes (6 DiffusionDB images, CC0; no ground truth for new views, so coverage only): along the
same exploration path (turn ±25°, then step forward and sideways), the empty share of each view fell from 22-48% to
5-41%. Recordings, worlds and pictures: `benchmarks/photo_world_showcase.py`.

A wider hidden layer behind occluding edges (`bg_layer_px` 48 or 96 instead of 24) changed nothing measurable
(+0.03 dB full frame), so it stays at 24.

## Full room video (TUM fr1_room, 40 s, 32 frames)

| | before (this morning's video settings) | after (today's defaults) |
|---|---|---|
| PSNR on unused frames | 6.88 | 13.47 |
| SSIM | 0.153 | 0.466 |
| view covered | 59% | 89% |
| build time | 28.3 s | 19.5 s |

Only 3 frames were held out, so these numbers are rough. fr1_room is fast and blurry and the SfM keeps few frames.

## Torn edges on real photos: what did not help (`results/real/photo_edge_variants.json`)

On the same 12 TUM photos (exposure-matched PSNR on observed pixels, edge band, full frame):

| variant | observed | edge band | full frame | holes |
|---|---|---|---|---|
| default | 19.89 | 17.00 | 15.67 | 0.7% |
| `depth_edge_snap=True` | 19.88 | 17.01 | 15.75 | 0.8% |
| `mesh_rel_thresh=0.02` | 19.95 | 17.09 | 15.18 | 1.6% |
| `mesh_rel_thresh=0.08` | 19.92 | 17.05 | 16.12 | 0.4% |

None moves the edge band by more than 0.1 dB, so defaults stay. A looser cut (0.08) raises the full-frame number
only by stretching surfaces across depth jumps instead of leaving gaps, which looks smeared, so it is not adopted.
The edge band gap (about 3 dB) comes from the depth model's soft object boundaries and from camera pose error in the
real frames (several pixels on fr1). A sharper depth model is the likely fix, not mesh settings.

## Exported .glb worlds now keep the photo's sharpness (`benchmarks/glb_roundtrip_check.py`)

The check builds a world, exports it as .glb, loads the file back and renders both
along the same 48-frame exploration path. The score is PSNR of the .glb against the
in-memory world, so it measures only what export loses.

Two export problems were found:

1. Hidden background faces (`LABEL_LAYER`) were coloured from the photo, so they
   took the colour of whatever stands in front of them. Now they keep their own colours.
2. The single xatlas texture atlas gave most of its area to far and estimated
   surfaces. On the mansion scene the median photo-seen face got 0 texels, so the
   .glb looked blocky. Now faces seen in a photo use that photo directly as their
   texture (`orbis/export/view_texture.py`, nodes `world-view{id}`), the estimated
   margin uses its own canvas (`world-view{id}-estimated`), and only the rest goes
   through the baked atlas (`world`).

| Scene | Old exporter mean / min dB | New mean / min dB |
|---|---|---|
| AI mansion 184cf9e6 | 16.31 / 15.39 | 28.33 / 26.26 |
| AI interior 7a316425 | 29.06 / 26.39 | 29.17 / 27.02 |
| Real TUM desk photo | 30.35 / 29.03 | 33.34 / 31.85 |

`export_glb(..., view_textures=False)` gives the old single-atlas output.

## Sky-filled pictures, ground near the horizon, viewer pace (commit 9fe1f69)

- **Sky-filled pictures.** Depth Anything gives sky a disparity near zero. When sky covered
  over half the frame, the median used to normalise depth was a sky value, so the street and
  buildings of the night-street scene (12f1d229) came out about a millionth as deep as the
  sky and collapsed onto the camera: the source view rendered 48% empty. Disparity is now
  floored at 2% of the near disparity and normalised over the pixels above the floor.
  Source view coverage 52% -> 97.6%. The floor touches 0-12% of pixels in 8 real TUM
  frames and 65% in the night street; scores on 12 real TUM photos are unchanged
  (observed 16.53 dB, full frame 12.31 vs 12.31 dB, gaps -10/10/20).
- **Ground near the horizon.** The depth-ratio cut dropped faces where the ground recedes
  steeply, leaving a black crack along the horizon. `mesh_plane_ratio=1.5` keeps a cut
  face when disparity changes linearly through it (a surface at a grazing angle, not a step).
  Night street source view 97.6% -> 98.2%; 12 real TUM photos unchanged.
- **Viewer pace.** Both downloadable viewers moved a fixed distance per step, so in a world
  a fraction of a unit deep one key press crossed the street. They now scale steps by the
  world's solid median depth (`scene_scale` in exporters.py). The showcase walk uses the
  same scale (`_scene_scale`), so it no longer flies past every object in sky-filled scenes.
