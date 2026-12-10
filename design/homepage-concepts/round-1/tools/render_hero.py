"""Render hero images for the homepage concepts from a real Orbis world (no post-processing beyond resize/crop)."""
import sys, json, time
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, "/home/user/world")
from orbis.world import World, LABEL_SKY
from orbis.viz import clay_colors, _u8
from orbis.camera import yaw_pitch_pose
from orbis.geometry.raster import render_gaussians, render_mesh

out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
w = World.load(sys.argv[1])
c0 = w.views[0].camera
print("base cam", c0.width, c0.height, "fx", getattr(c0, "fx", None))
scene = w.mesh.keep_faces(w.mesh.face_label != LABEL_SKY)
meta = {}
from orbis.camera import Camera
f0 = float(c0.K[0, 0]); print("fx0", f0, "vfov", np.degrees(2 * np.arctan(c0.height / 2 / f0)))
for name, (W, H), yaw, pitch, vfov in (("wide", (int(sys.argv[6]), int(sys.argv[7])), float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])),):
    # isotropic pinhole (fx == fy): no stretching; vertical field of view chosen explicitly
    f = (H / 2) / np.tan(np.radians(vfov) / 2)
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]], float)
    cam = Camera(K, c0.c2w @ yaw_pitch_pose([0, 0, 0], yaw, pitch), W, H)
    t = time.time()
    rgb, _, alpha = render_gaussians(w.gaussians, cam)
    tag = f"{W}x{H}_y{int(yaw)}_p{int(pitch)}_f{vfov:g}"
    Image.fromarray(_u8(rgb)).save(out / f"splat_{tag}.png")
    cc = clay_colors(scene, cam.center)
    crgb, _, mask, _ = render_mesh(scene.verts, scene.faces, cc, cam)
    Image.fromarray(_u8(crgb)).save(out / f"clay_{tag}.png")
    meta[tag] = {"size": [cam.width, cam.height], "splat_coverage": round(float((alpha > 0.5).mean()), 3),
                  "clay_coverage": round(float(mask.mean()), 3), "seconds": round(time.time() - t, 1)}
    print(tag, meta[tag], flush=True)
    if name == "wide":
        break
(out / f"meta_{tag}.json").write_text(json.dumps(meta, indent=1))
