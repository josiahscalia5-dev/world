"""Does the exported world file look like the world it came from? (Duet, second account.)

Builds a single-image world, exports it with ``export_all`` and loads ``world.glb`` back from disk (trimesh). Both the
in-memory world and the loaded file are rendered along the same exploration path (turn ±25°, then step forward and
sideways). Reports PSNR between them per step and writes side-by-side pictures (in-memory | exported .glb).

The .glb is textured; for this check its texture is sampled at the vertices (trimesh ``to_color``), so fine texture
detail is slightly softened in the exported column. That affects both runs of a before/after comparison equally.

    python -I benchmarks/glb_roundtrip_check.py OUT_DIR IMG [IMG ...]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.photo_world_showcase import _cam, _path  # noqa: E402
from orbis.camera import points_opencv_to_opengl  # noqa: E402
from orbis.config import Config  # noqa: E402
from orbis.export.exporters import export_all  # noqa: E402
from orbis.geometry.raster import render_mesh  # noqa: E402
from orbis.pipelines.core import image_to_world_view  # noqa: E402
from orbis.world import LABEL_SKY, World  # noqa: E402


def load_glb(path):
    import trimesh
    sc = trimesh.load(str(path), force="scene")
    Vs, Fs, Cs, off = [], [], [], 0
    for name, geom in sc.geometry.items():
        if "collider" in name.lower() or "colonly" in name.lower() or "sky" in name.lower() or not hasattr(geom, "faces") or not len(geom.faces):
            continue
        T = sc.graph.get(name)[0] if name in sc.graph.nodes else np.eye(4)
        V = trimesh.transformations.transform_points(geom.vertices, T)
        vis = geom.visual
        mat = getattr(vis, "material", None)
        tex = getattr(mat, "baseColorTexture", None) if mat is not None else None
        if getattr(vis, "uv", None) is not None and tex is not None:
            t = np.asarray(tex.convert("RGB"), np.float32) / 255.0
            uv = np.asarray(vis.uv, np.float64)
            x = np.clip(uv[:, 0] * t.shape[1] - 0.5, 0, t.shape[1] - 1)
            y = np.clip((1 - uv[:, 1]) * t.shape[0] - 0.5, 0, t.shape[0] - 1)
            C = t[y.round().astype(int), x.round().astype(int)]
        else:
            C = np.asarray(vis.to_color().vertex_colors if hasattr(vis, "to_color") else vis.vertex_colors)[:, :3] / 255.0
        Vs.append(points_opencv_to_opengl(V))  # the flip is its own inverse: back to the engine's OpenCV frame
        Fs.append(geom.faces + off)
        Cs.append(C)
        off += len(V)
    return (np.concatenate(Vs).astype(np.float32), np.concatenate(Fs).astype(np.int64),
            np.concatenate(Cs).astype(np.float32))


def _u8(x):
    return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)


def _psnr(a, b, m):
    if not m.any():
        return None
    e = np.mean((a[m].astype(np.float64) - b[m].astype(np.float64)) ** 2)
    return round(float(10 * np.log10(255 ** 2 / max(e, 1e-9))), 2)


def main(out, images, size=512):
    from benchmarks.run_video_suite import _models_and_settings
    models = _models_and_settings()[0]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in images:
        img = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        s0 = size / max(img.shape[:2])
        img = cv2.resize(img, (round(img.shape[1] * s0) // 2 * 2, round(img.shape[0] * s0) // 2 * 2),
                         interpolation=cv2.INTER_AREA)
        w = World({"mode": "glb_check"})
        image_to_world_view(w, img, models, Config().settings)
        name = Path(p).stem[:8]
        export_all(w, out / name, formats=("glb",))
        V, F, C = load_glb(out / name / "world.glb")
        m = w.mesh.keep_faces(w.mesh.face_label != LABEL_SKY)
        v = w.views[0]
        med = float(np.median(v.depth[np.isfinite(v.depth)]))
        ps = []
        for k, (yaw, fwd, side) in enumerate(_path(med)):
            cam = _cam(v.camera, yaw, fwd, side)
            ra, _, ma, _ = render_mesh(m.verts, m.faces, m.colors, cam)
            rb, _, mb, _ = render_mesh(V, F, C, cam)
            a8, b8 = _u8(ra), _u8(rb)
            ps.append(_psnr(a8, b8, ma & mb))
            if k in (6, 18, 40):
                cv2.imwrite(str(out / f"{name}_view{k:02d}_memory_vs_glb.jpg"),
                            cv2.cvtColor(np.concatenate([a8, b8], 1), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
        row = {"image": Path(p).name, "glb_vs_memory_psnr_mean": round(float(np.mean([x for x in ps if x])), 2),
               "glb_vs_memory_psnr_min": min(x for x in ps if x)}
        rows.append(row)
        print(json.dumps(row), flush=True)
    (out / "report.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
