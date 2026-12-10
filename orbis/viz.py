"""Visual QC: multi-perspective renders that expose real 3D structure.

* splat renders from rotated AND translated cameras (parallax / disocclusion are visible)
* clay (normal-shaded) mesh renders: geometry without texture, so depth is not "painted"
* bird's-eye cutaway: the mesh seen from above with everything above a height removed
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .camera import Camera, look_at, yaw_pitch_pose
from .geometry.raster import render_gaussians, render_mesh
from .world import LABEL_SKY, MeshData, World


def vertex_normals(m: MeshData) -> np.ndarray:
    V = m.verts.astype(np.float64)
    F = m.faces
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    n = np.zeros_like(V)
    for k in range(3):
        np.add.at(n, F[:, k], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def clay_colors(m: MeshData, cam_center: np.ndarray) -> np.ndarray:
    """Headlight-style shading from the viewing position + a key light: reveals shape."""
    n = vertex_normals(m)
    to_cam = cam_center[None] - m.verts
    to_cam /= np.maximum(np.linalg.norm(to_cam, axis=1, keepdims=True), 1e-9)
    key = np.array([0.3, -0.8, -0.5])
    key /= np.linalg.norm(key)
    s = 0.25 + 0.55 * np.abs((n * to_cam).sum(1)) + 0.2 * np.clip(n @ key, 0, 1)
    base = np.array([0.86, 0.84, 0.80])
    return (s[:, None] * base[None]).astype(np.float32)


def _label(img: np.ndarray, text: str) -> np.ndarray:
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    w = 7 * len(text) + 10
    d.rectangle([0, 0, w, 18], fill=(0, 0, 0))
    d.text((5, 3), text, fill=(255, 255, 255))
    return np.asarray(im)


def _u8(x):
    return (np.clip(x, 0, 1) * 255).astype(np.uint8)


def gallery(world: World, out_dir, size: tuple[int, int] | None = None) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    c0 = world.views[0].camera
    W, H = size or (c0.width, c0.height)
    base = c0.resized(W, H)
    g, m = world.gaussians, world.mesh
    pts = m.verts[m.face_label != LABEL_SKY] if False else m.verts
    scene = m.keep_faces(m.face_label != LABEL_SKY)
    med = float(np.median(np.linalg.norm(scene.verts - c0.center, axis=1))) if scene.n_faces else 2.0
    shots = []
    # 1) rotations about the generation origin
    for yaw, pitch in ((0, 0), (-60, 0), (-120, 0), (60, 0), (0, 30), (0, -35)):
        cam = base.with_pose(c0.c2w @ yaw_pitch_pose([0, 0, 0], yaw, pitch))
        shots.append((f"rotate yaw {yaw} pitch {pitch}", cam))
    # 2) translations: walk into the scene (real parallax; black = never observed)
    for name, off, yaw in (("walk forward", [0, 0, 0.35 * med], -20), ("step left", [-0.3 * med, 0, 0.1 * med], 25),
                           ("step right + up", [0.3 * med, -0.15 * med, 0.1 * med], -35)):
        M = c0.c2w @ yaw_pitch_pose(np.asarray(off, float), yaw, 0)
        shots.append((f"{name} ({np.linalg.norm(off):.2f} m)", base.with_pose(M)))
    files = []
    for i, (name, cam) in enumerate(shots):
        rgb, _, alpha = render_gaussians(g, cam)
        img = _label(_u8(rgb), f"splats | {name}")
        fn = f"view_{i:02d}.jpg"
        Image.fromarray(img).save(out / fn, quality=88)
        files.append({"file": fn, "name": name, "kind": "splat", "coverage": round(float((alpha > 0.5).mean()), 3),
                      "camera": cam.to_opengl_dict()})
    # 3) clay renders of the mesh from translated viewpoints (geometry only, no texture)
    for i, (name, cam) in enumerate([shots[0], shots[6], shots[7]]):
        cc = clay_colors(scene, cam.center)
        rgb, _, mask, _ = render_mesh(scene.verts, scene.faces, cc, cam)
        fn = f"clay_{i:02d}.jpg"
        Image.fromarray(_label(_u8(rgb), f"mesh geometry (clay) | {name}")).save(out / fn, quality=88)
        files.append({"file": fn, "name": name, "kind": "clay", "coverage": round(float(mask.mean()), 3)})
    # 4) bird's-eye cutaway: remove geometry above camera height + margin (y is down)
    if scene.n_faces:
        cut_y = c0.center[1] - 0.15 * med
        cen = scene.verts[scene.faces].mean(1)
        below = scene.keep_faces(cen[:, 1] > cut_y)
        lo, hi = np.percentile(below.verts, 2, axis=0), np.percentile(below.verts, 98, axis=0)
        mid = (lo + hi) / 2
        ext = float(np.max(hi - lo))
        eye = mid + np.array([0.0, -1.6 * ext, -0.55 * ext])
        cam = Camera.from_fov(55, W, H, look_at(eye, mid, up=np.array([0.0, 0.0, 1.0])))
        for kind, cols in (("texture", below.colors), ("clay", clay_colors(below, eye))):
            rgb, _, _, _ = render_mesh(below.verts, below.faces, cols, cam)
            # draw source camera positions
            img = _u8(rgb)
            uv, z = cam.project(np.array([v.camera.center for v in world.views]))
            im = Image.fromarray(img)
            d = ImageDraw.Draw(im)
            for (u, v), zz in zip(uv, z):
                if zz > 0:
                    d.ellipse([u - 4, v - 4, u + 4, v + 4], outline=(255, 60, 60), width=2)
            fn = f"birdseye_{kind}.jpg"
            Image.fromarray(_label(np.asarray(im), f"bird's-eye cutaway ({kind}); red = generation cameras")).save(out / fn, quality=88)
            files.append({"file": fn, "name": f"bird's-eye cutaway ({kind})", "kind": "birdseye"})
    return {"dir": str(out), "images": files, "scene_scale_m": round(med, 3)}


def contact_sheet(out_dir, files: list[dict], cols: int = 3, tile_w: int = 384) -> str:
    out = Path(out_dir)
    ims = [Image.open(out / f["file"]) for f in files]
    th = int(tile_w * ims[0].height / ims[0].width)
    rows = (len(ims) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tile_w, rows * th), (20, 20, 20))
    for i, im in enumerate(ims):
        sheet.paste(im.resize((tile_w, th), Image.LANCZOS), ((i % cols) * tile_w, (i // cols) * th))
    p = out / "contact_sheet.jpg"
    sheet.save(p, quality=88)
    return str(p)
