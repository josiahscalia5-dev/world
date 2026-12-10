# Orbis

Orbis turns text, a single image or a video into a persistent, explorable 3D world: posed views, fused
Gaussian splats, a textured mesh and a spatial memory, exported as GLB, PLY, `.splat`, a Godot scene and a web
viewer. It runs on a CPU with free, commercially usable open models.

It is an engine, not an API wrapper. Orbis owns the 3D state, the planner, the spatial memory, alignment and
fusion, quality control with rollback, the renderers and the exports. Pretrained models are swappable plug-ins
picked by a license-aware registry.

- **Where things stand, with measured numbers:** [`docs/STATUS.md`](docs/STATUS.md) (single source of truth;
  §7 has the ✅ working / 🧪 experimental / ❌ missing table).
- **How it is built:** [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).
- **Which models and libraries, and why their licenses allow commercial use:** [`docs/AUDIT.md`](docs/AUDIT.md).
- **Handing the project to another assistant:** [`docs/AI_HANDOFF_BRIEF.md`](docs/AI_HANDOFF_BRIEF.md).

## Setup (Linux, Python 3.13, CPU)

```bash
uv venv .venv --python 3.13
uv pip install --python .venv/bin/python --no-deps --index-strategy unsafe-best-match \
    --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-lock.txt
uv pip install --python .venv/bin/python --no-deps -e .
.venv/bin/python -m pytest -q tests
```

`--no-deps` installs exactly the frozen set in the lock file (torch `2.15.0+cpu`, MoGe without its GPU/gradio
extras). With plain pip the same flags work: `pip install --no-deps --extra-index-url
https://download.pytorch.org/whl/cpu -r requirements-lock.txt`.

Model weights (about 6 GB) download from Hugging Face on first use. No GPU, API key or paid service is needed.

## Use

```bash
python -m orbis text2world "a cozy scandinavian living room with a sofa, wooden floor and large windows" \
    --seed 7 --steps 40 --out runs/living         # complete coverage: ring, floor, ceiling, walk-in, QC repair
python -m orbis image2world photo.jpg --steps 12 --out runs/photo
python -m orbis video2world clip.mp4 --out runs/clip
python -m orbis render-path runs/living/world --out runs/living/tour.mp4 --path look-around
python -m orbis export runs/living/world --out runs/living/export
python -m orbis evaluate runs/living/world
python -m orbis models                            # registered backends with license and hardware info
```

Add `--dry-run` to any generation command to see the time and cost estimate without running it.

Every job writes `report.json`: the estimate, measured stage timings, the models used with their licenses, the
QC metrics and the quality-gate verdict.

## Engine service (HTTP API, job queue, world library, assistant)

```bash
python -m orbis serve        # http://127.0.0.1:8787/api/v1 ; data in .orbis/service
```

The service is how a website or app drives the engine. Upload a photo or video, start jobs (text, image or video
to world, expand, edit, export, evaluate, render), poll their progress, browse the world library, download files,
embed the splat viewer, and talk to the Orbis assistant in plain English. Jobs run one at a time in a separate
worker process and survive restarts. Reference and integration guide: [`docs/API.md`](docs/API.md). OpenAPI:
`/api/v1/openapi.json`.

## Benchmarks

```bash
python -m benchmarks.run_video_benchmark --out results/video_bench.json   # synthetic room with ground truth
python -m benchmarks.run_image_edit_demo
```

Measured results are recorded in `docs/STATUS.md` §5, with the run that produced each number.

## Rules the code enforces

- **No spending.** `orbis/budget.py` has a fail-closed `SpendGuard`. A paid call needs `allow_paid`, a per-job
  cap, a per-month cap and `ORBIS_SPEND_AUTHORIZATION=<job_id>` all at once.
- **Commercial licenses only.** The default `LicensePolicy` excludes non-commercial weights. GPL/AGPL libraries
  are not linked; Blender may only run as a separate process.
- **Honest results.** Numbers in the docs come from real runs in this repository. Untested features are labelled
  experimental.
