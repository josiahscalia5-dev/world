"""``python -m orbis.jobservice``: run the Orbis job service."""

from __future__ import annotations

import argparse
import os
import signal
import sys
from pathlib import Path

from .api import OrbisService
from .store import JobStore
from .worker import Worker


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="orbis.jobservice", description="Orbis local job service (queue + HTTP API)")
    ap.add_argument("--host", default="127.0.0.1", help="bind address (default: this computer only)")
    ap.add_argument("--port", type=int, default=8700)
    ap.add_argument("--data", default=".orbis/service", help="folder for the job database and job folders")
    ap.add_argument("--concurrency", type=int, default=1, help="jobs run at the same time (CPU worlds are heavy: 1)")
    ap.add_argument("--config", default=None, help="Orbis YAML config passed to every job")
    ap.add_argument("--timeout", type=float, default=None, help="stop a job after this many seconds")
    ap.add_argument("--max-upload-mb", type=int, default=200)
    ap.add_argument("--no-postprocess", action="store_true",
                    help="skip lighting, navigation grid and bundle after each successful job")
    a = ap.parse_args(argv)

    token = os.environ.get("ORBIS_API_TOKEN") or None
    if a.host not in ("127.0.0.1", "localhost", "::1") and not token:
        print("Refusing to listen beyond this computer without ORBIS_API_TOKEN set.", file=sys.stderr)
        return 2
    data = Path(a.data)
    store = JobStore(data / "jobs.sqlite3")
    n = store.recover()
    if n:
        print(f"[service] {n} job(s) were left unfinished by the last run and are marked interrupted/failed")
    worker = Worker(store, data / "jobs", concurrency=a.concurrency, config=a.config, timeout_s=a.timeout,
                    postprocess=not a.no_postprocess)
    svc = OrbisService(store, worker, token=token, max_upload_bytes=a.max_upload_mb * 1024 * 1024,
                       max_body_bytes=int(a.max_upload_mb * 1024 * 1024 * 1.4) + 65536)
    srv = svc.make_server(a.host, a.port)
    worker.start()
    print(f"[service] listening on http://{a.host}:{srv.server_address[1]}  data={data.resolve()}"
          f"  auth={'bearer token' if token else 'none (local only)'}")

    def _shutdown(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _shutdown)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        worker.stop()
        store.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
