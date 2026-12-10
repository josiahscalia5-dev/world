"""``python -m orbis.lighting EXPORT_DIR``: estimate a world's lighting from its exported panorama.

Writes ``EXPORT_DIR/lighting.json`` and, when ``world.glb`` exists, ``world_lit.glb`` (the original GLB is left
untouched).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .estimate import estimate_lighting, load_panorama
from .gltf import add_light_to_glb


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="orbis.lighting", description=__doc__.splitlines()[0])
    ap.add_argument("export_dir", help="a world's export folder (holds panorama.png, world.glb)")
    ap.add_argument("--panorama", default="panorama.png")
    ap.add_argument("--glb", default="world.glb")
    ap.add_argument("--out-glb", default="world_lit.glb")
    ap.add_argument("--intensity-scale", type=float, default=1.0,
                    help="multiplies the key-light intensity written to the GLB (relative: ambient irradiance = 1)")
    ap.add_argument("--black-level", type=int, default=None,
                    help="pixels at or below this value are unknown (default 0 for PNG, 6 for JPEG)")
    a = ap.parse_args(argv)
    d = Path(a.export_dir)
    pano = d / a.panorama
    if not pano.is_file():
        print(f"no panorama at {pano}; export the world with the panorama format first", file=sys.stderr)
        return 2
    black = a.black_level if a.black_level is not None else (6 if pano.suffix.lower() in (".jpg", ".jpeg") else 0)
    est = estimate_lighting(load_panorama(pano), black_level=black).to_dict()
    est["source"] = a.panorama
    (d / "lighting.json").write_text(json.dumps(est, indent=1))
    out = {"lighting": "lighting.json", "key_kind": est["key_kind"], "key_direction": est["key_direction"],
           "key_to_ambient": est["key_to_ambient"], "coverage": est["coverage"], "notes": est["notes"]}
    if (d / a.glb).is_file():
        light = add_light_to_glb(d / a.glb, d / a.out_glb, est, a.intensity_scale)
        out["lit_glb"] = a.out_glb
        out["light_added"] = bool(light)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
