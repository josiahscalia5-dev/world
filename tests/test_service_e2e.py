"""End-to-end run of the engine service with the real geometry model (opt-in: it downloads MoGe-2 ViT-S, about
140 MB, and runs for several minutes on a CPU).

    ORBIS_E2E=1 python -m pytest -q tests/test_service_e2e.py -s

It uploads a real Orbis first view, builds a world from it through the HTTP API, exports it, edits it and renders a
camera path. Each step is checked against the files on disk.
"""

import os
from pathlib import Path

import numpy as np
import pytest

from _orbis_fixtures import Harness

pytestmark = pytest.mark.skipif(os.environ.get("ORBIS_E2E") != "1", reason="set ORBIS_E2E=1 to run (real model, slow)")
ROOT = Path(__file__).resolve().parents[1]
IMAGE = ROOT / "design" / "homepage-concepts" / "round-3" / "media" / "bakery-s7.jpg"
V1 = "/api/v1"


def test_photo_to_world_export_edit_and_tour_through_the_api(tmp_path):
    h = Harness(tmp_path / "home")
    try:
        st, _, up = h.call("POST", f"{V1}/uploads?filename=bakery.jpg", raw=IMAGE.read_bytes())
        assert st == 201 and up["media"] == "image"
        st, _, est = h.call("POST", f"{V1}/estimate", {"type": "image2world", "upload_id": up["id"], "steps": 0,
                                                        "evaluate": False})
        print("estimate:", est)
        st, _, job = h.call("POST", f"{V1}/jobs", {"type": "image2world", "upload_id": up["id"],
                                                    "prompt": "a cozy bakery interior", "steps": 0, "evaluate": False})
        assert st == 202, job
        job = h.wait_job(job["id"], timeout=3600)
        st, _, log = h.call("GET", f"{V1}/jobs/{job['id']}/log?offset=0&limit=1000000")
        print(log["text"][-3000:])
        assert job["status"] == "succeeded", job.get("error")
        st, _, w = h.call("GET", f"{V1}/worlds/{job['world_id']}")
        print("world:", {k: w.get(k) for k in ("id", "title", "status", "stats", "report", "viewer_urls")})
        assert w["status"] == "ready" and w["stats"]["gaussians"] > 50_000 and w["stats"]["mesh_faces"] > 1_000
        assert {"export/world.glb", "export/world.ply", "export/web/index.html", "export/panorama.png"} <= \
            {f["path"] for f in w["files"]}
        assert any(m["name"] == "moge2-vits" and m["license"] == "MIT" for m in w["report"]["models_used"])
        st, _, glb = h.call("GET", f"{w['files_base']}/export/world.glb")
        assert glb[:4] == b"glTF"

        # Duet's post-processing on a real world: lighting (+ lit GLB), navigation grid, .orbisworld bundle
        pp = w["postprocess"]
        print("postprocess:", pp)
        assert {"export/lighting.json", "export/navgrid.json", "world.orbisworld"} <= {f["path"] for f in w["files"]}
        assert pp["navigation"]["walkable_area_m2"] > 0 and pp["bundle"]["bytes"] > 1_000_000
        if "lit_glb" in pp["lighting"]:
            import json as _json
            import struct
            st, _, lit = h.call("GET", f"{w['files_base']}/export/world_lit.glb")
            n = struct.unpack("<I", lit[12:16])[0]
            gltf = _json.loads(lit[20:20 + n])
            assert "KHR_lights_punctual" in gltf.get("extensionsUsed", [])
        # save and restore through the API: download the bundle, upload it, import it, compare
        st, _, data = h.call("GET", f"{w['files_base']}/world.orbisworld")
        st, _, up2 = h.call("POST", f"{V1}/uploads?filename=bakery.orbisworld", raw=data)
        st, _, restored = h.call("POST", f"{V1}/worlds/import", {"upload_id": up2["id"]})
        assert st == 201 and restored["status"] == "ready", restored
        home0 = tmp_path / "home" / "worlds"
        a = np.load(home0 / w["id"] / "world" / "gaussians.npz")["means"]
        b = np.load(home0 / restored["id"] / "world" / "gaussians.npz")["means"]
        assert np.array_equal(a, b)
        print("bundle round trip: identical", len(a), "splats")

        # edit: remove a 60 cm block around the middle of the scene, as a new world
        home = tmp_path / "home" / "worlds"
        means = np.load(home / w["id"] / "world" / "gaussians.npz")["means"]
        # centre the box on a real surface point (the per-axis median of a room is usually empty air)
        c = means[np.argmin(np.linalg.norm(means - np.median(means, 0), axis=1))]
        box = [float(c[0] - 0.3), float(c[1] - 0.3), float(c[2] - 0.3), float(c[0] + 0.3), float(c[1] + 0.3),
               float(c[2] + 0.3)]
        st, _, ej = h.call("POST", f"{V1}/jobs", {"type": "edit", "world_id": w["id"], "op": "remove", "box": box,
                                                   "export_formats": ["glb", "web"]})
        ej = h.wait_job(ej["id"], timeout=1800)
        assert ej["status"] == "succeeded", ej.get("error")
        removed = ej["result"]["edit"]["removed_gaussians"]
        after = np.load(home / ej["world_id"] / "world" / "gaussians.npz")["means"]
        assert removed > 0 and len(after) == len(means) - removed
        print("edit removed", removed, "splats")

        # a camera-path video of the original world
        st, _, rj = h.call("POST", f"{V1}/jobs", {"type": "render_path", "world_id": w["id"], "path": "look-around",
                                                   "frames": 24})
        rj = h.wait_job(rj["id"], timeout=1800)
        assert rj["status"] == "succeeded", rj.get("error")
        video = home / w["id"] / rj["result"]["video"]
        assert video.is_file() and video.stat().st_size > 1000

        st, _, a = h.call("POST", f"{V1}/assistant", {"message": f"describe {w['id']}"})
        print("assistant:", a["reply"])
        assert "Gaussian splats" in a["reply"]
    finally:
        h.close()
