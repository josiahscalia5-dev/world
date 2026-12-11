# Correction agents for image worlds (Claude Duet, second account, `duet/correction-agent`)

Two agents decide, for each photo, how to correct the depth that an image world is lifted from. Neither needs
ground truth: they lift candidates through the real pipeline (`image_to_world_view`) into scratch worlds and judge
them by how well each world redraws its own photo and whether it opens holes when a camera moves a little. What
they are worth is measured separately, on held-out cameras the agents never see.

| Agent | File | Decides |
|---|---|---|
| Whole-photo | `orbis/agents/image_correction.py` (report v3) | one of: none, edge snap, plane flatten, both |
| Per-region | `orbis/agents/region_correction.py` (report v3) | per plane and per edge segment: keep the fix or the original |

Both plug in as a wrapper around the geometry model, so the pipeline and CLI do not change:

```python
from orbis.agents.image_correction import CorrectingModels
from orbis.agents.region_correction import RegionCorrectingModels
wrapped = RegionCorrectingModels(models, settings)          # or CorrectingModels(models, settings)
view = image_to_world_view(world, photo, wrapped, settings)
wrapped.reports[0]   # every candidate / region, its measured gain, what was kept and why
wrapped.maps[0]      # region agent: 1 = depth changed, 2 = put back to the original
```

## How they decide

**Whole-photo agent.** (1) *Gate:* if the floor and walls already lie on their planes (tight-RANSAC plane RMS below
0.6 % of depth) the depth is left alone. (2) Build snap, flatten, both; lift each. (3) Keep a candidate only if its
world redraws the photo >= 0.3 dB better and the probe cameras (small moves, different from the test cameras) see
no more than 1 % new holes. (4) Best accepted candidate wins; otherwise the original is kept.

**Per-region agent.** Units are the corrections' own regions: each plane flatten would pull (floor, each wall,
table top) and each connected edge segment snap would move (largest 8). (1) Same gate. (2) Each unit is applied on
its own and lifted; a unit "helps" at >= +0.1 dB redraw with no new holes and "hurts" at <= -0.1 dB.
(3) Two region results are lifted: *kept* (original + every unit that helped) and *pruned* (the whole-photo choice
with every unit that hurt put back to the original). (4) The best redraw among kept, pruned and the whole-photo
choice wins if it beats the original by >= 0.3 dB; otherwise the original stays.

## Results (all measured; `benchmarks/correction_agent_ab.py`)

Held-out PSNR is on 4 cameras that move away from the photo (strafe 0.25 m, dolly 0.3 m, turn 12 deg, rise 0.15 m),
scored only on pixels the photo saw. "Oracle pick" uses the truth to pick the best fixed setting per photo (an upper
bound for the whole-photo choice). Rooms are synthetic (`benchmarks/synthetic.make_room`); "dav2" is the real
Depth Anything V2 Small (Apache-2.0) run on those photos and fitted to the true depth by scale and shift.

### Whole-photo agent, fresh photos (16 per model, none used to design the agent; `results/correction_agent_ab_fresh.json`, `..._dav2_fresh.json`)

| Depth | none | best fixed | agent | oracle pick | agent vs none: mean, better / worse / same |
|---|---|---|---|---|---|
| simulated, typical errors | 36.89 dB | 37.42 (snap+flatten) | **37.63** | 37.69 | +0.74 dB, 12 / 0 / 4 |
| simulated, heavy errors | 34.87 | 35.06 (snap+flatten) | **35.40** | 35.58 | +0.53 dB, 8 / 0 / 8 |
| true depth | 38.87 | 38.87 (none) | **38.87** | 39.25 | 0.00, 0 / 0 / 16 (all left alone) |
| real: Depth Anything V2 Small | 35.53 | 36.20 (snap) | **36.25** | 36.49 | +0.72 dB, 9 / 3 / 4 (worst -0.66) |

On the 16 design photos with Depth Anything V2 Small: none 36.00, best fixed (snap) 36.54, agent 36.61, +0.61 dB,
10 better / 2 worse (worst -0.15) (`results/correction_agent_ab_dav2.json`).

### What the gate fixed (report v2 to v3)

Run 1 (v2, no gate, `results/correction_agent_ab_v2.json`) changed 9 of 16 true-depth photos, made 7 worse (worst
-0.96 dB) and raised floor error from 0.17 cm to 0.75 cm: on perfect depth the redraw can still rise after a
"fix". Measured plane RMS: true depth 0.16-0.43 % of depth, simulated model depth 0.8-1.1 %, Depth Anything V2
about 0.66 % on the first photo checked. The 0.6 % gate is calibrated on these; a real model with cleaner planes
would be left alone more often, which is the safe direction.

### Per-region agent

Fresh photos drawn with a new seed (16 per model, none used to design either agent; `results/region_agent_ab_fresh9.json`):

| Depth | none | best fixed | whole-photo agent | region agent | region vs none | region vs whole-photo |
|---|---|---|---|---|---|---|
| simulated, typical errors | 36.97 dB | 37.20 | 37.57 | **37.71** | +0.74, 12 / 1 / 3 | +0.13, 7 / 1 / 8 |
| simulated, heavy errors | 35.37 | 35.37 (none) | 35.70 | **35.87** | +0.50, 10 / 0 / 6 | +0.16, 8 / 0 / 8 |
| real: Depth Anything V2 Small | 35.53 | 35.73 (snap) | 35.84 | **35.93** | +0.40, 9 / 1 / 6 | +0.09, 5 / 1 / 10 |

(better / worse / same; worst single photo: -0.19, 0.00 and -0.28 dB against none.) On these photos the region
agent kept "regions that helped" 13 times, "whole-photo fix minus regions that hurt" 5 times, and fell back to the
whole-photo choice or no change in the rest. Cost: about 3-4 times the whole-photo agent (one scratch lift per
plane and per edge segment).

## Real photos: TUM RGB-D desk and room (`benchmarks/correction_agent_tum.py`)

12 real Kinect colour photos (6 from freiburg1_desk, 6 from freiburg1_room; TUM RGB-D, CC BY 4.0). Depth Anything V2
Small predicts depth, fitted to the Kinect depth by scale and shift. Each world is rendered from the true cameras of
real frames that were not used (taken 0.1 to 0.2 s before or after) and scored on pixels the source photo also saw.
Results: `results/correction_agent_tum.json`; pictures (source | real unused photo | none | agent | region) were
saved per photo.

| variant | held-out PSNR (dB) | held-out depth AbsRel | seconds per photo |
|---|---|---|---|
| none | 16.95 | 0.0366 | 1.7 |
| whole-photo agent | 16.95 (+0.00; 3 better, 1 worse, 8 same) | 0.0372 | 12.4 |
| per-region agent | 16.97 (+0.02; 4 better, 2 worse, 6 same; worst -0.16) | 0.0372 | 42.3 |

**Conclusion: on real photos neither agent changes the result measurably.** The differences are far smaller than the
gap between any render and the real photo (about 17 dB, from real exposure, blur and sensor noise), and depth AbsRel
got slightly worse (0.0366 to 0.0372). The gains on simulated rooms (+0.4 to +0.7 dB) came from fixing the kinds of
error the simulator puts in (ragged edges, bumpy planes); fitted DA-V2 depth on these real photos has few of those.
So the agents are safe here (worst case -0.37 dB whole-photo, -0.16 dB per region) but not yet useful on real
photos, and the per-region agent costs about 40 s more per photo for nothing. Recommendation until a real-photo
win is shown: ship with `correct="photo"` or `"off"` for real photos, and look for the real error elsewhere
(colour and exposure, areas the photo never saw, large-scale warp of floors and walls, which these edits do not fix).

## Time and memory per world (`benchmarks/world_cost.py`, `results/world_cost.json`)

One fresh process per world, this 4-core CPU container, no GPU, real TUM photos 480 x 360.

| world | wall seconds | CPU seconds | peak memory |
|---|---|---|---|
| one photo, no correction | 8.1 (5 of it loading the depth model) | 11 | 1.16 GB |
| one photo, whole-photo agent | 21.5 | 34 | 1.36 GB |
| one photo, per-region agent | 63.2 | 116 | 1.37 GB |
| video, 11 frames used | 13.1 | 22 | 1.35 GB |
| video, 22 frames used | 23.0 | 44 | 1.45 GB |

Not included: filling unseen areas and expanding the world (inpainting and text-to-image models are not installed
here and would dominate cost), export, and serving. A model kept loaded in a running service saves the ~5 s load per
world. These are measurements for planning, not prices.

## Negative results (kept so nobody repeats them)

* **Whole-image warp correction from planarity** (fit a low-order multiplicative depth warp so planes become flat,
  alternating, joint linear and Manhattan-constrained least squares): ill-posed; it even damaged true depth
  (AbsRel 0 to 0.11). Dropped.
* **Stretched-triangle share at the probe cameras** as a signal: always about 0 (the mesher already cuts big depth
  jumps). Replaced by the source redraw.
* **Per-superpixel candidate choice** (first region agent): picking a candidate per colour superpixel from per-pixel
  redraw error gave a composite that redrew worse than the whole-photo choice on 8 of 8 photos, also with feathered
  seams. Half an edge snapped and half not is a new error; units fixed this.

## Limits (honest)

* The signal is the source redraw. It ranks candidates like the held-out views in most photos, not all (3 of 16
  real-model photos got worse with the whole-photo agent).
* Only depth is corrected (edges, planes). Colour, lighting, missing geometry and inferred areas are not touched.
* The large low-frequency floor warp of Depth Anything V2 (floor RMS about 8-10 cm) is not fixed by either
  correction; that is the biggest remaining geometry error with the real model.
* Rooms are synthetic. Real footage (TUM RGB-D) needs cvg.cit.tum.de, not reachable from this session yet.
* Cost per photo (CPU, 4 cores, 480x320): whole-photo agent about 5 s, region agent about 15-20 s.
