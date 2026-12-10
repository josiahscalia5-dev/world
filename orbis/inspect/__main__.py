"""python -m orbis.inspect <job_folder> [--fix]   (writes export/inspection.json; --fix writes world/mesh_corrected.npz)"""

from __future__ import annotations

import argparse
import json
import sys

from .job import inspect_job


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m orbis.inspect", description=__doc__)
    ap.add_argument("job", help="engine job folder (holds world/ and export/) or a world folder")
    ap.add_argument("--views", type=int, default=6, help="source views to re-render and compare")
    ap.add_argument("--fix", action="store_true", help="also apply the suggested mesh corrections (new file)")
    a = ap.parse_args(argv)
    rep = inspect_job(a.job, max_views=a.views)
    print(json.dumps({k: rep[k] for k in ("score", "verdict", "corrections")}, indent=1))
    for i in rep["issues"][:12]:
        print(f"  [{i['severity']}] {i['where']}: {i['detail']} -> {i['fix']}")
    if a.fix and rep["corrections"]:
        from pathlib import Path
        from ..correct import correct_world
        w = Path(a.job) / "world" if (Path(a.job) / "world" / "mesh.npz").is_file() else Path(a.job)
        print(json.dumps(correct_world(w, rep["corrections"]), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
