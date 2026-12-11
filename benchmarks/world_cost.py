"""Time and memory per world, for membership pricing (Duet, second account). Measures, does not price.

One fresh process per measurement, so peak memory (ru_maxrss) belongs to that world alone. Each run reports wall
seconds per stage, total CPU seconds and peak resident memory. Inputs are real TUM RGB-D photos (CC BY 4.0).

    photo  one photo -> world: load Depth Anything V2 Small, predict depth, lift, correction agent (off/photo/region)
    video  N frames of a real video -> fused world with video_to_world (same depth model)

Not covered: the inpainting/expansion models (not installed here) and GPU runs. Numbers are for this 4-core CPU
container; a GPU would change them a lot.

    python -I benchmarks/world_cost.py DATA/rgbd_dataset_freiburg1_desk --out results/world_cost.json  (videos of 12 and 24 frames)
"""

from __future__ import annotations

import argparse
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _models():
    from orbis.models.manager import ModelManager
    from orbis.registry import LicensePolicy
    return ModelManager(LicensePolicy(), "cpu", 10.0, {"geometry": "depth-anything-v2-small"})


def _frames(seq, n):
    """`n` real frames over 8 s of the sequence, 480 px wide, undistorted (benchmarks.tum_rgbd)."""
    from benchmarks.tum_rgbd import load_tum
    return load_tum(seq, n=max(n, 6), seconds=8.0).frames[:n]


def run_one(kind, seq, mode, n):
    t0 = time.perf_counter()
    stages = {}
    models = _models()
    geo = models.get("geometry")
    stages["load_model"] = time.perf_counter() - t0
    if kind == "photo":
        from orbis.pipelines.core import Settings, image_to_world_view
        from orbis.world import World
        photo = _frames(seq, 1)[0]
        s = Settings()
        t = time.perf_counter()
        r = geo(photo, resolution_level=s.geometry_resolution_level)
        stages["depth"] = time.perf_counter() - t

        class Fixed:
            def get(self, task):
                return self

            def __call__(self, image, fov_x=None, resolution_level=7):
                return r

        m = Fixed()
        if mode == "photo":
            from orbis.agents.image_correction import CorrectingModels
            m = CorrectingModels(Fixed(), s)
        elif mode == "region":
            from orbis.agents.region_correction import RegionCorrectingModels
            m = RegionCorrectingModels(Fixed(), s)
        t = time.perf_counter()
        w = World({})
        image_to_world_view(w, photo, m, s)
        stages["lift_and_correct"] = time.perf_counter() - t
        size = {"pixels": int(photo.shape[0] * photo.shape[1]), "triangles": int(len(w.mesh.faces))}
    else:
        from orbis.pipelines.core import Settings
        from orbis.pipelines.video import video_to_world
        frames = _frames(seq, n)
        t = time.perf_counter()
        w = video_to_world("", models, Settings(), max_frames=len(frames), frames=frames, log=lambda *a, **k: None)
        stages["video_to_world"] = time.perf_counter() - t
        size = {"frames": len(frames), "views": len(w.views)}
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return {"kind": kind, "mode": mode, "stages_s": {k: round(v, 2) for k, v in stages.items()},
            "wall_s": round(time.perf_counter() - t0, 2), "cpu_s": round(ru.ru_utime + ru.ru_stime, 1),
            "peak_rss_mb": round(ru.ru_maxrss / 1024), **size}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seq")
    ap.add_argument("--out", default="results/world_cost.json")
    ap.add_argument("--child", nargs=3)
    a = ap.parse_args()
    if a.child:
        print(json.dumps(run_one(a.child[0], a.seq, a.child[1], int(a.child[2]))))
        return
    rows = []
    for kind, mode, n in (("photo", "off", 1), ("photo", "photo", 1), ("photo", "region", 1), ("video", "off", 12),
                          ("video", "off", 24)):
        p = subprocess.run([sys.executable, "-I", __file__, a.seq, "--child", kind, mode, str(n)],
                           capture_output=True, text=True, cwd=ROOT)
        line = [ln for ln in p.stdout.splitlines() if ln.startswith("{")]
        row = json.loads(line[-1]) if line else {"kind": kind, "mode": mode, "error": p.stderr[-800:]}
        print(row, flush=True)
        rows.append(row)
    import os
    out = {"machine": {"cpus": os.cpu_count(), "device": "cpu"}, "rows": rows}
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
