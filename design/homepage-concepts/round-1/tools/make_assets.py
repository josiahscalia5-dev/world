"""Homepage concept assets, all rendered from one real Orbis world (no retouching, only crops and resizes).

usage: make_assets.py <world_dir> <out_dir> [orb|stills|cloud|walk]...
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, "/home/user/world")
from orbis.camera import Camera, yaw_pitch_pose  # noqa: E402
from orbis.geometry.raster import render_gaussians, render_mesh  # noqa: E402
from orbis.viz import _u8, clay_colors  # noqa: E402
from orbis.world import LABEL_SKY, World  # noqa: E402

world_dir, out = Path(sys.argv[1]), Path(sys.argv[2])
jobs = set(sys.argv[3:]) or {"orb", "stills", "cloud", "walk"}
out.mkdir(parents=True, exist_ok=True)
w = World.load(world_dir)
c0 = w.views[0].camera
VFOV0 = float(np.degrees(2 * np.arctan(c0.height / 2 / c0.K[1, 1])))


def cam(W, H, vfov, yaw=0.0, pitch=0.0, off=(0, 0, 0)):
    """Isotropic pinhole (fx == fy) posed relative to the world's first camera."""
    f = (H / 2) / np.tan(np.radians(vfov) / 2)
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])
    return Camera(K, c0.c2w @ yaw_pitch_pose(np.asarray(off, float), yaw, pitch), W, H)


def splat(c):
    rgb, _, alpha = render_gaussians(w.gaussians, c)
    return _u8(rgb), float((alpha > 0.5).mean())


scene = None


def clay(c):
    global scene
    if scene is None:
        scene = w.mesh.keep_faces(w.mesh.face_label != LABEL_SKY)
    rgb, _, mask, _ = render_mesh(scene.verts, scene.faces, clay_colors(scene, c.center), c)
    return _u8(rgb), float(mask.mean())


def save(img, name, q=86):
    p = out / name
    if name.endswith(".jpg"):
        Image.fromarray(img).save(p, quality=q, optimize=True, progressive=True)
    else:
        Image.fromarray(img).save(p)
    print(name, img.shape[1], "x", img.shape[0], f"{p.stat().st_size / 1024:.0f} KB", flush=True)


if "stills" in jobs:
    # the first camera's own square field of view: the cleanest region of the world
    c = cam(1800, 1800, VFOV0)
    col, cov = splat(c)
    cl, ccov = clay(c)
    print("coverage", cov, ccov)
    # crops: rows past ~88 % show edge fragments in both corners, so every crop stops above them
    save(col[135:1575, :], "room-5x4.jpg")                    # 1800 x 1440
    save(cl[135:1575, :], "room-clay-5x4.jpg")
    save(col[300:1425, :], "room-16x10.jpg")                  # 1800 x 1125
    save(cl[300:1425, :], "room-clay-16x10.jpg")
    save(col[:1575, 90:1350], "room-portrait.jpg")            # 1260 x 1575 (4:5)

if "walk" in jobs:
    for name, off, yaw, pitch in (("walk", (0.0, 0.0, 0.5), -8.0, 0.0), ("corner", (-0.25, 0.0, 0.35), 18.0, 0.0),
                                  ("look-up", (0.0, 0.0, 0.2), -4.0, 14.0)):
        c = cam(1600, 1000, 34.0, yaw=yaw, pitch=pitch, off=off)
        img, cov = splat(c)
        print(name, "coverage", round(cov, 4))
        save(img, f"cand-{name}.jpg")

if "orb" in jobs:
    n, size = 60, 360
    with tempfile.TemporaryDirectory() as td:
        for k in range(n):
            yaw = 7.0 * np.sin(2 * np.pi * k / n)
            pitch = 1.5 * np.sin(4 * np.pi * k / n)
            img, _ = splat(cam(size, size, VFOV0 - 6, yaw=yaw, pitch=pitch))
            Image.fromarray(img).save(f"{td}/f{k:03d}.png")
            if k in (0, n // 4, 3 * n // 4):
                Image.fromarray(img).save(out / f"orb-check-{k:03d}.png")
        Image.open(f"{td}/f000.png").convert("RGB").save(out / "orb-poster.jpg", quality=88)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "15", "-i", f"{td}/f%03d.png",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", "-preset", "slow",
                        "-movflags", "+faststart", "-an", str(out / "orb.mp4")], check=True)
    print("orb.mp4", f"{(out / 'orb.mp4').stat().st_size / 1024:.0f} KB")

if "cloud" in jobs:
    g = np.load(world_dir / "gaussians.npz")
    w2c = np.linalg.inv(c0.c2w)
    pc = g["means"] @ w2c[:3, :3].T + w2c[:3, 3]          # first-camera frame: x right, y down, z forward
    col = g["colors"]
    front = (pc[:, 2] > 0.35) & (np.abs(pc[:, 0]) < 1.25 * pc[:, 2] + 0.6) & (np.linalg.norm(pc, axis=1) < 9)
    idx = np.flatnonzero(front)
    rng = np.random.default_rng(7)
    idx = rng.choice(idx, size=min(70000, idx.size), replace=False)
    p, cc = pc[idx], col[idx]
    pivot = np.median(p, axis=0)
    print("kept", idx.size, "of", int(front.sum()), "pivot", pivot.round(3), "extent", np.percentile(p, [2, 98], axis=0).round(2))
    q = np.clip(np.round((p - pivot) * 2000), -32767, 32767).astype("<i2")
    rgb = np.clip(np.round(cc * 255), 0, 255).astype(np.uint8)
    (out / "points.bin").write_bytes(q.tobytes() + rgb.tobytes())
    print("points.bin", f"{(out / 'points.bin').stat().st_size / 1024:.0f} KB")
    np.save(out / "pivot.npy", pivot)
