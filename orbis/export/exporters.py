"""Exports: 3DGS .ply / .splat, textured glTF-binary (.glb), camera paths, Godot scene,
web viewer and a manifest with model licenses for commercial compliance.

All exported files use Y-up, right-handed, metres (glTF / three.js / Godot convention).
Unity (glTFast) and Unreal (glTF importer) convert from glTF automatically.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2
import numba as nb
import numpy as np
from PIL import Image

from ..camera import CameraPath, points_opencv_to_opengl
from ..geometry.mesh_ops import decimate, repair_mesh
from ..world import LABEL_LAYER, LABEL_SKY, MeshData, World


# ------------------------------------------------------------------------------------
# texture baking
# ------------------------------------------------------------------------------------
@nb.njit(cache=True)
def _uv_raster(uvpx, faces, size):
    fid = np.full((size, size), -1, np.int32)
    bary = np.zeros((size, size, 3), np.float32)
    for f in range(faces.shape[0]):
        a, b, c = faces[f, 0], faces[f, 1], faces[f, 2]
        ax, ay, bx, by, cx, cy = uvpx[a, 0], uvpx[a, 1], uvpx[b, 0], uvpx[b, 1], uvpx[c, 0], uvpx[c, 1]
        area = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
        if abs(area) < 1e-12:
            continue
        x0 = max(int(np.floor(min(ax, bx, cx))) - 1, 0)
        x1 = min(int(np.ceil(max(ax, bx, cx))) + 1, size - 1)
        y0 = max(int(np.floor(min(ay, by, cy))) - 1, 0)
        y1 = min(int(np.ceil(max(ay, by, cy))) + 1, size - 1)
        for y in range(y0, y1 + 1):
            sy = y + 0.5
            for x in range(x0, x1 + 1):
                sx = x + 0.5
                w0 = ((bx - sx) * (cy - sy) - (cx - sx) * (by - sy)) / area
                w1 = ((cx - sx) * (ay - sy) - (ax - sx) * (cy - sy)) / area
                w2 = 1.0 - w0 - w1
                # small negative tolerance gives conservative coverage at chart borders
                if w0 < -0.02 or w1 < -0.02 or w2 < -0.02:
                    continue
                if fid[y, x] >= 0 and min(w0, w1, w2) < 0:
                    continue
                fid[y, x] = f
                bary[y, x, 0] = w0
                bary[y, x, 1] = w1
                bary[y, x, 2] = w2
    return fid, bary


def bilinear(img: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Bilinear sample img (H,W,C) at float pixel coords (edge-clamped). No size limits."""
    H, W = img.shape[:2]
    x = np.clip(x, 0, W - 1.001)
    y = np.clip(y, 0, H - 1.001)
    x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    a, b = img[y0, x0], img[y0, x0 + 1]
    c, d = img[y0 + 1, x0], img[y0 + 1, x0 + 1]
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


def bake_texture(mesh: MeshData, world: World, size: int = 2048):
    """UV-unwrap (xatlas) and bake colour by projecting each texel into the view that
    generated its face (higher resolution than vertex colours, survives decimation)."""
    import xatlas
    vmap, idx, uv = xatlas.parametrize(mesh.verts, mesh.faces.astype(np.uint32))
    V = mesh.verts[vmap].astype(np.float64)
    F = idx.astype(np.int64)
    uvpx = np.stack([uv[:, 0] * size, (1 - uv[:, 1]) * size], 1).astype(np.float64)
    fid, bary = _uv_raster(uvpx, F, size)
    tex = np.zeros((size, size, 3), np.float32)
    have = fid >= 0
    ff = fid[have]
    b = bary[have].astype(np.float64)
    P = b[:, 0:1] * V[F[ff, 0]] + b[:, 1:2] * V[F[ff, 1]] + b[:, 2:3] * V[F[ff, 2]]
    # fallback colour: interpolated vertex colours
    Cv = mesh.colors[vmap].astype(np.float64)
    col = b[:, 0:1] * Cv[F[ff, 0]] + b[:, 1:2] * Cv[F[ff, 1]] + b[:, 2:3] * Cv[F[ff, 2]]
    fview = mesh.face_view[ff].copy()
    # hidden background (behind occluding edges) and estimated surroundings keep their own colours: the photo shows
    # the occluder at those pixels, so projecting it would paint ghost copies of object edges (Duet, shared fix)
    fview[mesh.face_label[ff] == LABEL_LAYER] = -1
    views = {v.id: v for v in world.views}
    for vid in np.unique(fview):
        if vid not in views:
            continue
        v = views[vid]
        sel = fview == vid
        uvv, z = v.camera.project(P[sel])
        ok = (z > 0) & (uvv[:, 0] >= 0) & (uvv[:, 1] >= 0) & (uvv[:, 0] < v.camera.width - 1) & (uvv[:, 1] < v.camera.height - 1)
        if not ok.any():
            continue
        img = v.image.astype(np.float32) / 255.0
        samp = bilinear(img, uvv[ok, 0] - 0.5, uvv[ok, 1] - 0.5)
        tmp = col[sel]
        tmp[ok] = samp
        col[sel] = tmp
    tex[have] = col
    # pad charts so mip-mapping/bilinear filtering doesn't bleed black
    t8 = (np.clip(tex, 0, 1) * 255).astype(np.uint8)
    hole = (~have).astype(np.uint8)
    for _ in range(4):
        dil = cv2.dilate(t8, np.ones((3, 3), np.uint8))
        grow = cv2.dilate((1 - hole), np.ones((3, 3), np.uint8)).astype(bool) & hole.astype(bool)
        t8[grow] = dil[grow]
        hole[grow] = 0
    return V.astype(np.float32), F, uv.astype(np.float32), Image.fromarray(t8), float(have.mean())


def _textured_trimesh(V, F, uv, tex: Image.Image, name: str):
    import trimesh
    mat = trimesh.visual.material.PBRMaterial(name=name, baseColorTexture=tex, metallicFactor=0.0, roughnessFactor=1.0,
                                              doubleSided=True)
    vis = trimesh.visual.TextureVisuals(uv=uv, material=mat)
    return trimesh.Trimesh(points_opencv_to_opengl(V.astype(np.float64)), F, visual=vis, process=False)


def export_glb(world: World, path: Path, max_faces: int = 200_000, tex_size: int = 2048, collider_faces: int = 20_000,
               include_sky: bool = True, view_textures: bool = True) -> dict:
    import trimesh
    m = world.mesh
    rep = {}
    scene_mesh, rep["repair"] = repair_mesh(m.keep_faces(m.face_label != LABEL_SKY))
    if scene_mesh.n_faces > max_faces:
        scene_mesh = decimate(scene_mesh, 1 - max_faces / scene_mesh.n_faces)
    rep["faces"] = scene_mesh.n_faces
    scene = trimesh.Scene()
    rest = scene_mesh
    if view_textures and world.views:
        # faces a photo saw use that photo as their texture, at full resolution (Duet, shared fix; see
        # orbis/export/view_texture.py); only the rest goes through the UV atlas
        from .view_texture import view_textured_parts
        parts, rest = view_textured_parts(scene_mesh, world)
        for vid, sub, uvv, img in parts:
            nm = f"world-view{vid}"
            scene.add_geometry(_textured_trimesh(sub.verts, sub.faces, uvv, img, nm), node_name=nm, geom_name=nm)
        rep["photo_textured_faces"] = int(sum(p[1].n_faces for p in parts))
    if rest.n_faces:
        V, F, uv, tex, cov = bake_texture(rest, world, tex_size)
        rep["texture_coverage"] = round(cov, 4)
        scene.add_geometry(_textured_trimesh(V, F, uv, tex, "world"), node_name="world", geom_name="world")
    sky = m.keep_faces(m.face_label == LABEL_SKY)
    if include_sky and sky.n_faces:
        if sky.n_faces > 50_000:
            sky = decimate(sky, 1 - 50_000 / sky.n_faces)
        Vs, Fs, uvs, texs, _ = bake_texture(sky, world, 1024)
        scene.add_geometry(_textured_trimesh(Vs, Fs, uvs, texs, "sky"), node_name="sky", geom_name="sky")
        rep["sky_faces"] = sky.n_faces
    if collider_faces and scene_mesh.n_faces:
        col = decimate(scene_mesh, max(0.0, 1 - collider_faces / scene_mesh.n_faces)) if scene_mesh.n_faces > collider_faces else scene_mesh
        cm = trimesh.Trimesh(points_opencv_to_opengl(col.verts.astype(np.float64)), col.faces, process=False)
        # Godot import hint: "-colonly" -> static collision body without visible mesh
        scene.add_geometry(cm, node_name="world-colonly", geom_name="world-colonly")
        rep["collider_faces"] = col.n_faces
    data = scene.export(file_type="glb")
    Path(path).write_bytes(data)
    rep["bytes"] = len(data)
    return rep


def export_godot_scene(path: Path, glb_name: str, cam) -> None:
    gl = cam.to_opengl_dict()
    M = np.array(gl["matrix_world_column_major"]).reshape(4, 4).T
    b, o = M[:3, :3], M[:3, 3]
    tf = ", ".join(f"{x:.6f}" for x in [b[0, 0], b[1, 0], b[2, 0], b[0, 1], b[1, 1], b[2, 1], b[0, 2], b[1, 2], b[2, 2], *o])
    Path(path).write_text(f"""[gd_scene load_steps=2 format=3]

[ext_resource type="PackedScene" path="res://{glb_name}" id="1_world"]

[node name="GeneratedWorld" type="Node3D"]

[node name="World" parent="." instance=ExtResource("1_world")]

[node name="Camera3D" type="Camera3D" parent="."]
transform = Transform3D({tf})
fov = {gl['fov_y_deg']:.3f}
current = true

[node name="Sun" type="DirectionalLight3D" parent="."]
transform = Transform3D(0.866, -0.25, 0.433, 0, 0.866, 0.5, -0.5, -0.433, 0.75, 0, 10, 0)
""")


VIEWER_HTML = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Orbis world viewer</title>
<style>html,body{margin:0;height:100%;background:#111;color:#ddd;font:13px system-ui}#info{position:absolute;left:10px;top:8px}</style>
<script type="importmap">{"imports":{"three":"https://cdn.jsdelivr.net/npm/three@0.178.0/build/three.module.js",
"three/addons/":"https://cdn.jsdelivr.net/npm/three@0.178.0/examples/jsm/",
"@sparkjsdev/spark":"https://cdn.jsdelivr.net/npm/@sparkjsdev/spark@0.1.10/dist/spark.module.js"}}</script>
</head><body><div id="info">Orbis world - drag to look, WASD to move. Splats rendered with Spark (MIT).</div>
<script type="module">
import * as THREE from "three";
import { SparkRenderer, SplatMesh } from "@sparkjsdev/spark";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
const renderer = new THREE.WebGLRenderer({antialias:false});
renderer.setSize(innerWidth, innerHeight); document.body.appendChild(renderer.domElement);
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(__FOV__, innerWidth/innerHeight, 0.01, 2000);
camera.position.set(0, 0, 0.01);
scene.add(new SparkRenderer({renderer}));
const splats = new SplatMesh({url: "world.ply"}); scene.add(splats);
const controls = new OrbitControls(camera, renderer.domElement); controls.target.set(0,0,-1); controls.update();
const keys = {}; addEventListener("keydown", e=>keys[e.key]=true); addEventListener("keyup", e=>keys[e.key]=false);
addEventListener("resize", ()=>{camera.aspect=innerWidth/innerHeight;camera.updateProjectionMatrix();renderer.setSize(innerWidth,innerHeight);});
renderer.setAnimationLoop(()=>{const d=new THREE.Vector3();camera.getWorldDirection(d);d.multiplyScalar(0.01*__STEP__);
 if(keys.w){camera.position.add(d);controls.target.add(d);} if(keys.s){camera.position.sub(d);controls.target.sub(d);}
 controls.update(); renderer.render(scene, camera);});
</script></body></html>
"""


def scene_scale(world: World) -> float:
    """Typical distance to the solid scene (median view depth, leaving out sky and haze at the
    far cap), so the viewers walk at a pace that fits the world. Relative-depth photo worlds
    can be a fraction of a unit deep; a fixed step crossed a whole street in a second (Duet)."""
    ds = []
    for v in world.views:
        d = np.asarray(v.depth, np.float32)
        d = d[np.isfinite(d) & (d > 0)]
        if d.size:
            solid = d[d < 0.9 * d.max()]
            ds.append(solid if solid.size > 0.05 * d.size else d)
    return float(np.median(np.concatenate(ds))) if ds else 3.0


def export_all(world: World, out_dir, formats=("ply", "splat", "glb", "godot", "camera", "viewer", "panorama"),
               models_used: list | None = None, path: CameraPath | None = None, glb_max_faces: int = 200_000,
               pano_size: tuple[int, int] = (2560, 1280)) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    files, rep = {}, {}
    if "ply" in formats:
        world.gaussians.save_ply(out / "world.ply", y_up=True)
        files["gaussian_splats_ply"] = "world.ply"
    if "splat" in formats:
        world.gaussians.save_splat(out / "world.splat", y_up=True)
        files["gaussian_splats_splat"] = "world.splat"
    if "glb" in formats and world.mesh.n_faces:
        rep["glb"] = export_glb(world, out / "world.glb", max_faces=glb_max_faces)
        files["textured_mesh_glb"] = "world.glb"
    cam0 = world.views[0].camera
    if "godot" in formats and "textured_mesh_glb" in files:
        export_godot_scene(out / "world.tscn", "world.glb", cam0)
        files["godot_scene"] = "world.tscn"
    if "camera" in formats:
        p = path or CameraPath.look_around(cam0.center, 360, 0, 9, cam0.K, cam0.width, cam0.height)
        (out / "camera_path.json").write_text(p.to_json(120))
        (out / "cameras.json").write_text(json.dumps([{"view": v.id, "kind": v.kind, **v.camera.to_opengl_dict()} for v in world.views], indent=1))
        files["camera_path"] = "camera_path.json"
        files["source_cameras"] = "cameras.json"
    if "viewer" in formats:
        (out / "viewer.html").write_text(VIEWER_HTML.replace("__FOV__", f"{cam0.fov_y:.1f}")
                                         .replace("__STEP__", f"{scene_scale(world):.4g}"))
        files["web_viewer"] = "viewer.html"
    if "web" in formats and len(world.gaussians):
        # the engine's own WebGL2 Gaussian-splat viewer: index.html fetches world.json and world.bin from its folder
        from .web import export_web
        rep["web"] = export_web(world, out / "web", info={"prompt": world.meta.get("prompt"),
                                                         "scene_type": world.meta.get("scene_type"),
                                                         "scale": round(scene_scale(world), 4)})
        shutil.copyfile(Path(__file__).with_name("viewer") / "index.html", out / "web" / "index.html")
        files["web_splat_viewer"] = "web/index.html"
    if "panorama" in formats:
        from .panorama import render_equirect
        pano, cov = render_equirect(world, width=pano_size[0], height=pano_size[1])
        Image.fromarray(pano).save(out / "panorama.png")
        files["panorama_equirect"] = "panorama.png"
        rep["panorama"] = {"width": pano_size[0], "height": pano_size[1], "coverage": cov}
    manifest = {
        "generator": "orbis",
        "units": "metres" if world.meta.get("metric", True) else "arbitrary",
        "up_axis": "+Y", "forward": "-Z", "handedness": "right",
        "scene_type": world.meta.get("scene_type"),
        "prompt": world.meta.get("prompt"),
        "files": files,
        "stats": {"gaussians": len(world.gaussians), "mesh_faces": world.mesh.n_faces, "views": len(world.views)},
        "models_used": models_used or [],
        "license_notice": ("Outputs were produced with the models listed above. Models under OpenRAIL licenses carry "
                           "use-based restrictions that must be passed on to downstream users of the outputs."),
        "export_report": rep,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str))
    return manifest


def copy_viewer_assets(out_dir):
    """Viewer loads three.js + Spark from a CDN; nothing to copy. Kept for offline bundling."""
    return shutil.which("node") is not None
