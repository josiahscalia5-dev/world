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
