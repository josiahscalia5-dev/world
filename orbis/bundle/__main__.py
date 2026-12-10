"""``python -m orbis.bundle pack|verify|unpack|info``: single-file world bundles."""

from __future__ import annotations

import argparse
import json
import sys

from .bundle import BundleError, bundle_info, pack_world, unpack_world, verify_bundle


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="orbis.bundle", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pack", help="pack a saved world folder into a .orbisworld file")
    p.add_argument("world"); p.add_argument("out")
    p.add_argument("--export", default=None); p.add_argument("--report", default=None); p.add_argument("--note", default="")
    p = sub.add_parser("verify"); p.add_argument("bundle")
    p = sub.add_parser("info"); p.add_argument("bundle")
    p = sub.add_parser("unpack"); p.add_argument("bundle"); p.add_argument("out"); p.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "pack":
            m = pack_world(a.world, a.out, a.export, a.report, a.note)
            print(json.dumps({"bundle": a.out, "files": len(m["files"]), "total_bytes": m["total_bytes"]}, indent=1))
        elif a.cmd == "verify":
            r = verify_bundle(a.bundle)
            print(json.dumps(r, indent=1))
            return 0 if r["ok"] else 1
        elif a.cmd == "info":
            print(json.dumps(bundle_info(a.bundle), indent=1))
        else:
            print(json.dumps({"world": str(unpack_world(a.bundle, a.out, a.overwrite))}, indent=1))
    except BundleError as ex:
        print(f"error: {ex}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
