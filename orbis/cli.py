"""Command line interface: ``python -m orbis <command> ...``"""

from __future__ import annotations

import argparse
import json
import sys


def main(argv=None):
    ap = argparse.ArgumentParser(prog="orbis", description="Spatial world generation engine (CPU/GPU, free models)")
    ap.add_argument("--config", default=None, help="YAML config (default: safe built-in defaults)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("models", help="list registered backends with license + hardware info")
    sub.add_parser("hardware", help="show detected hardware")

    def common(p, steps_default):
        p.add_argument("--out", required=True)
        p.add_argument("--steps", type=int, default=steps_default, help="world-expansion steps")
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--no-eval", action="store_true")
        p.add_argument("--no-export", action="store_true")
        p.add_argument("--dry-run", action="store_true", help="only estimate cost and check budget")
        p.add_argument("--greedy", action="store_true", help="legacy greedy next-best-view expansion instead of "
                       "complete coverage (ring + floor/ceiling + walk-in + QC repair)")

    p = sub.add_parser("text2world"); p.add_argument("prompt"); common(p, None)
    p = sub.add_parser("image2world"); p.add_argument("image"); p.add_argument("--prompt", default=""); common(p, 0)
    p = sub.add_parser("video2world"); p.add_argument("video", help="video file or folder of frames")
    p.add_argument("--frames", type=int, default=24)
    p.add_argument("--no-prep", action="store_true", help="skip frame preparation (keyframes, HUD/letterbox masks, exposure normalization)")
    common(p, 0)
    p = sub.add_parser("expand"); p.add_argument("world", help="saved world dir"); common(p, 4)

    p = sub.add_parser("edit", help="edit a saved world")
    p.add_argument("world"); p.add_argument("--out", required=True)
    p.add_argument("--select", help="text query, e.g. 'sofa'")
    p.add_argument("--box", nargs=6, type=float, help="xmin ymin zmin xmax ymax zmax (world frame)")
    p.add_argument("--op", choices=["remove", "move", "recolor", "regenerate"], required=True)
    p.add_argument("--translate", nargs=3, type=float, default=[0, 0, 0])
    p.add_argument("--rgb", nargs=3, type=float, default=None, help="tint colour 0..1")
    p.add_argument("--prompt", default="", help="prompt for regenerate")
    p.add_argument("--seed", type=int, default=0)

    p = sub.add_parser("export"); p.add_argument("world"); p.add_argument("--out", required=True)
    p = sub.add_parser("evaluate"); p.add_argument("world"); p.add_argument("--prompt", default="")
    p = sub.add_parser("render-path", help="render a camera path to mp4 (look-around/orbit/dolly)")
    p.add_argument("world"); p.add_argument("--out", required=True)
    p.add_argument("--path", choices=["look-around", "orbit", "dolly"], default="look-around")
    p.add_argument("--frames", type=int, default=72); p.add_argument("--fps", type=int, default=24)
    p.add_argument("--yaw-span", type=float, default=90.0); p.add_argument("--distance", type=float, default=0.5)

    p = sub.add_parser("serve", help="run the engine service: HTTP API, job queue, world library and assistant")
    p.add_argument("--host", default="127.0.0.1", help="address to listen on (default: this computer only)")
    p.add_argument("--port", type=int, default=8787)
    p.add_argument("--home", default=None, help="service data folder (default: $ORBIS_HOME or .orbis/service)")
    p.add_argument("--cors-origin", action="append", default=[],
                   help="also allow browser calls from this origin, e.g. https://myapp.example (repeatable; '*' "
                        "allows any). localhost origins are always allowed")
    p.add_argument("--token", default=None, help="require this bearer token (default: $ORBIS_API_TOKEN; unset = no "
                                                 "token, fine for local use)")
    p.add_argument("--workers", type=int, default=1, help="jobs run at the same time (default 1: they are heavy)")
    p.add_argument("--max-upload-mb", type=int, default=512)

    a = ap.parse_args(argv)
    if a.cmd == "serve":
        from .service.api import serve
        return serve(a.home, a.config, a.host, a.port, a.cors_origin, a.token, a.workers, a.max_upload_mb)
    from .config import Config
    cfg = Config.load(a.config)

    if a.cmd == "models":
        from .orchestrator import license_table
        for c in license_table():
            print(f"{c['task']:11s} {c['name']:26s} {c['license']:38s} commercial={c['commercial']:12s} "
                  f"params={c['params_m']:.0f}M ram={c['ram_gb']}GB devices={','.join(c['devices'])}")
        return 0
    if a.cmd == "hardware":
        from .hardware import detect
        print(json.dumps(detect(cfg.device).to_dict(), indent=1))
        return 0

    from .orchestrator import Engine
    eng = Engine(cfg)
    if a.cmd in ("text2world", "image2world", "video2world", "expand"):
        kw = dict(steps=a.steps, seed=a.seed, evaluate=not a.no_eval, export=not a.no_export, dry_run=a.dry_run,
                  complete=not getattr(a, "greedy", False))
        if a.cmd == "text2world":
            r = eng.run("text2world", a.out, prompt=a.prompt, **kw)
        elif a.cmd == "image2world":
            r = eng.run("image2world", a.out, image=a.image, prompt=a.prompt, **kw)
        elif a.cmd == "video2world":
            r = eng.run("video2world", a.out, video=a.video, frames=a.frames, prep=not a.no_prep, **kw)
        else:
            from .world import World
            r = eng.run("expand", a.out, world=World.load(a.world), **kw)
        print(json.dumps({k: r.get(k) for k in ("job_id", "status", "estimate", "actual_seconds")}, indent=1, default=str))
        if "qc" in r:
            print(json.dumps(r["qc"]["gate"], indent=1))
        return 0
    from .world import World
    w = World.load(a.world)
    if a.cmd == "edit":
        from .pipelines.edit import apply_edit
        rep = apply_edit(w, eng.models, cfg.settings, query=a.select, box=a.box, op=a.op, translate=a.translate,
                         rgb=a.rgb, prompt=a.prompt, seed=a.seed)
        w.save(a.out)
        print(json.dumps(rep, indent=1, default=str))
    elif a.cmd == "export":
        from .export.exporters import export_all
        print(json.dumps(export_all(w, a.out), indent=1, default=str))
    elif a.cmd == "evaluate":
        from .qc.metrics import evaluate, quality_gate
        r = evaluate(w, eng.models, a.prompt or w.meta.get("prompt", ""))
        r["gate"] = quality_gate(r, cfg.gates or None)
        print(json.dumps(r, indent=1, default=str))
    elif a.cmd == "render-path":
        from .pipelines.camera_control import render_path
        print(json.dumps(render_path(w, a.out, a.path, a.frames, a.fps, a.yaw_span, a.distance), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
