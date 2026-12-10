"""World state: posed views (RGB-D), a Gaussian cloud, a mesh, spatial memory and provenance."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from .camera import Camera
from .geometry.gaussians import GaussianCloud

LABEL_NONE, LABEL_SKY, LABEL_LAYER = -1, 1, 2  # LAYER: hidden background behind occluding edges


@dataclass
class View:
    id: int
    camera: Camera
    image: np.ndarray  # (H,W,3) uint8
    depth: np.ndarray  # (H,W) float32 camera z, inf where invalid
    valid: np.ndarray  # (H,W) bool: pixels whose depth is trusted (not sky)
    kind: str = "source"  # source | generated | captured
    prompt: str = ""
    meta: dict = field(default_factory=dict)


@dataclass
class MeshData:
    verts: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.float32))
    faces: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.int64))
    colors: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.float32))
    face_view: np.ndarray = field(default_factory=lambda: np.zeros((0,), np.int32))
    face_label: np.ndarray = field(default_factory=lambda: np.zeros((0,), np.int16))

    @property
    def n_faces(self):
        return int(len(self.faces))

    @staticmethod
    def concat(items) -> "MeshData":
        items = [m for m in items if m is not None and m.n_faces]
        if not items:
            return MeshData()
        off = np.cumsum([0] + [len(m.verts) for m in items[:-1]])
        return MeshData(
            np.concatenate([m.verts for m in items]).astype(np.float32),
            np.concatenate([m.faces + o for m, o in zip(items, off)]),
            np.concatenate([m.colors for m in items]).astype(np.float32),
            np.concatenate([m.face_view for m in items]),
            np.concatenate([m.face_label for m in items]),
        )

    def keep_faces(self, fmask: np.ndarray) -> "MeshData":
        faces = self.faces[fmask]
        used = np.unique(faces)
        remap = np.full(len(self.verts), -1, np.int64)
        remap[used] = np.arange(len(used))
        return MeshData(self.verts[used], remap[faces], self.colors[used], self.face_view[fmask], self.face_label[fmask])

    def to_trimesh(self):
        import trimesh
        vc = np.concatenate([np.clip(self.colors, 0, 1) * 255, np.full((len(self.verts), 1), 255)], 1).astype(np.uint8)
        return trimesh.Trimesh(self.verts, self.faces, vertex_colors=vc, process=False)


class World:
    def __init__(self, meta: dict | None = None):
        self.views: list[View] = []
        self.gaussians = GaussianCloud()
        self.mesh = MeshData()
        self.meta: dict = meta or {}
        self.meta.setdefault("provenance", [])
        self.memory = None  # SpatialMemory, attached by pipelines

    # ---- bookkeeping ---------------------------------------------------------------
    def next_view_id(self) -> int:
        return (max(v.id for v in self.views) + 1) if self.views else 0

    def view(self, vid: int) -> View:
        return next(v for v in self.views if v.id == vid)

    def log(self, event: str, **kw):
        self.meta["provenance"].append({"event": event, **kw})

    def scene_extent(self) -> float:
        g = self.gaussians
        if not len(g):
            return 1.0
        pts = g.means[g.label != LABEL_SKY]
        if not len(pts):
            return 1.0
        lo, hi = np.percentile(pts, 2, axis=0), np.percentile(pts, 98, axis=0)
        return float(np.linalg.norm(hi - lo))

    # ---- persistence ---------------------------------------------------------------
    def save(self, path):
        p = Path(path)
        (p / "views").mkdir(parents=True, exist_ok=True)
        vmeta = []
        for v in self.views:
            Image.fromarray(v.image).save(p / "views" / f"{v.id:03d}.png")
            np.savez_compressed(p / "views" / f"{v.id:03d}_depth.npz", depth=v.depth.astype(np.float32), valid=v.valid)
            vmeta.append({"id": v.id, "camera": v.camera.to_dict(), "kind": v.kind, "prompt": v.prompt, "meta": v.meta})
        g = self.gaussians
        np.savez_compressed(p / "gaussians.npz", **{k: getattr(g, k) for k in
                                                     ["means", "scales", "quats", "opacities", "colors", "view_id", "pix", "label"]})
        m = self.mesh
        np.savez_compressed(p / "mesh.npz", verts=m.verts, faces=m.faces, colors=m.colors, face_view=m.face_view, face_label=m.face_label)
        (p / "world.json").write_text(json.dumps({"meta": self.meta, "views": vmeta}, indent=1, default=_json_default))
        if self.memory is not None:
            self.memory.save(p / "memory")

    @staticmethod
    def load(path) -> "World":
        p = Path(path)
        d = json.loads((p / "world.json").read_text())
        w = World(d["meta"])
        for vm in d["views"]:
            img = np.asarray(Image.open(p / "views" / f"{vm['id']:03d}.png").convert("RGB"))
            z = np.load(p / "views" / f"{vm['id']:03d}_depth.npz")
            w.views.append(View(vm["id"], Camera.from_dict(vm["camera"]), img, z["depth"], z["valid"], vm["kind"], vm["prompt"], vm["meta"]))
        gz = np.load(p / "gaussians.npz")
        w.gaussians = GaussianCloud(*(gz[k] for k in ["means", "scales", "quats", "opacities", "colors", "view_id", "pix", "label"]))
        mz = np.load(p / "mesh.npz")
        w.mesh = MeshData(mz["verts"], mz["faces"], mz["colors"], mz["face_view"], mz["face_label"])
        if (p / "memory").exists():
            from .memory.spatial_memory import SpatialMemory
            w.memory = SpatialMemory.load(p / "memory")
        return w


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)
