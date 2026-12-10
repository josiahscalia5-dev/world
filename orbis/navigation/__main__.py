"""``python -m orbis.navigation WORLD_DIR``: build the walkable navigation grid of a saved world."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .navgrid import build_navgrid, load_world_mesh


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="orbis.navigation", description=__doc__.splitlines()[0])
    ap.add_argument("world", help="saved world folder (holds mesh.npz)")
    ap.add_argument("--out", default=None, help="navgrid JSON path (default: <world>/navgrid.json)")
    ap.add_argument("--cell", type=float, default=0.1)
    ap.add_argument("--agent-height", type=float, default=1.6)
    ap.add_argument("--agent-radius", type=float, default=0.25)
    ap.add_argument("--step-height", type=float, default=0.25)
    ap.add_argument("--max-slope", type=float, default=30.0)
    ap.add_argument("--path", nargs=6, type=float, metavar=("X0", "Y0", "Z0", "X1", "Y1", "Z1"),
                    help="also find a path between two world points (OpenCV world frame)")
    a = ap.parse_args(argv)
    w = Path(a.world)
    if not (w / "mesh.npz").is_file():
        print(f"no mesh.npz in {w}", file=sys.stderr)
        return 2
    g = build_navgrid(*load_world_mesh(w), cell=a.cell, agent_height=a.agent_height, agent_radius=a.agent_radius,
                      step_height=a.step_height, max_slope_deg=a.max_slope)
    out = Path(a.out) if a.out else w / "navgrid.json"
    g.save(out)
    rep = {"navgrid": str(out), "up": g.up.round(4).tolist(), **g.stats()}
    if a.path:
        p = g.find_path(a.path[:3], a.path[3:])
        rep["path"] = None if p is None else [q.round(3).tolist() for q in p]
    print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
