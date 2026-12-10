"""Shared helpers for the engine-service tests: a tiny real world and an in-process HTTP harness."""

from __future__ import annotations

import io
import json
import threading
import time
import urllib.error
import urllib.request

import numpy as np


def make_tiny_world(prompt: str = "a tiny test wall"):
    """A real World: one 32x24 view of a coloured wall 2 m ahead, its splats and a 96-face mesh."""
    from orbis.camera import Camera
    from orbis.geometry.gaussians import GaussianCloud
    from orbis.world import MeshData, View, World

    W, H, z = 32, 24, 2.0
    cam = Camera.from_fov(60.0, W, H)
    img = np.zeros((H, W, 3), np.uint8)
    img[..., 0] = np.linspace(0, 255, W).astype(np.uint8)[None, :]
    img[..., 1] = 120
    img[..., 2] = np.linspace(255, 0, H).astype(np.uint8)[:, None]
    w = World({"mode": "test", "prompt": prompt, "scene_type": "interior"})
    w.views = [View(0, cam, img, np.full((H, W), z, np.float32), np.ones((H, W), bool), "source", prompt)]
    K = cam.K
    ys, xs = np.mgrid[0:H, 0:W]
    X = (xs + 0.5 - K[0, 2]) / K[0, 0] * z
    Y = (ys + 0.5 - K[1, 2]) / K[1, 1] * z
    means = np.stack([X.ravel(), Y.ravel(), np.full(W * H, z)], 1).astype(np.float32)
    n = len(means)
    w.gaussians = GaussianCloud(means=means, scales=np.full((n, 3), 0.03, np.float32),
                                quats=np.tile([1.0, 0, 0, 0], (n, 1)).astype(np.float32),
                                opacities=np.ones(n, np.float32), colors=(img.reshape(-1, 3) / 255).astype(np.float32),
                                view_id=np.zeros(n, np.int32), pix=np.arange(n, dtype=np.int64),
                                label=np.full(n, -1, np.int16))
    gx, gy = 9, 7
    uu, vv = np.meshgrid(np.linspace(0, W, gx), np.linspace(0, H, gy))
    verts = np.stack([((uu - K[0, 2]) / K[0, 0] * z).ravel(), ((vv - K[1, 2]) / K[1, 1] * z).ravel(),
                      np.full(gx * gy, z)], 1).astype(np.float32)
    faces = []
    for j in range(gy - 1):
        for i in range(gx - 1):
            a = j * gx + i
            faces += [[a, a + gx, a + 1], [a + 1, a + gx, a + gx + 1]]
    faces = np.array(faces, np.int64)
    w.mesh = MeshData(verts, faces, np.full((len(verts), 3), 0.6, np.float32), np.zeros(len(faces), np.int32),
                      np.full(len(faces), -1, np.int16))
    return w


def save_tiny_world(path, prompt: str = "a tiny test wall"):
    make_tiny_world(prompt).save(path)
    return path


def png_bytes(w: int = 48, h: int = 32) -> bytes:
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray((np.random.default_rng(0).random((h, w, 3)) * 255).astype(np.uint8)).save(buf, "PNG")
    return buf.getvalue()


class Harness:
    """Runs an OrbisService HTTP server on a free port in a background thread."""

    def __init__(self, home, **kw):
        from orbis.service.api import OrbisService
        kw.setdefault("quiet", True)
        self.svc = OrbisService(home, **kw)
        self.srv = self.svc.make_server("127.0.0.1", 0)
        self.base = f"http://127.0.0.1:{self.srv.server_address[1]}"
        self.thread = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.thread.start()

    def call(self, method: str, path: str, body=None, headers: dict | None = None, raw: bytes | None = None):
        data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
        h = dict(headers or {})
        if body is not None and raw is None:
            h.setdefault("Content-Type", "application/json")
        req = urllib.request.Request(self.base + path, data=data, method=method, headers=h)
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                payload, status, hdrs = r.read(), r.status, dict(r.headers)
        except urllib.error.HTTPError as e:
            payload, status, hdrs = e.read(), e.code, dict(e.headers)
        ctype = hdrs.get("Content-Type", "")
        return status, hdrs, (json.loads(payload) if ctype.startswith("application/json") and payload else payload)

    def wait_job(self, job_id: str, timeout: float = 600.0, headers: dict | None = None) -> dict:
        t0 = time.time()
        while time.time() - t0 < timeout:
            st, _, job = self.call("GET", f"/api/v1/jobs/{job_id}", headers=headers)
            assert st == 200, job
            if job["status"] in ("succeeded", "failed", "cancelled"):
                return job
            time.sleep(0.5)
        raise TimeoutError(f"job {job_id} still {job['status']} after {timeout} s")

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()
        self.svc.close()
