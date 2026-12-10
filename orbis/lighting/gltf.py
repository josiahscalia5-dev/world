"""Add an estimated key light to a GLB as a ``KHR_lights_punctual`` directional light.

Only the GLB's JSON chunk changes; the binary chunk (meshes, textures) is copied byte for byte. The light hangs
on a new node added to every scene; the ambient term and SH irradiance go into ``scene.extras.orbis_lighting``
because glTF has no standard ambient light. Running it again replaces the earlier Orbis light, not adds one.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

_MAGIC = 0x46546C67  # b"glTF"
_JSON = 0x4E4F534A
_BIN = 0x004E4942
_EXT = "KHR_lights_punctual"
_NODE_NAME = "orbis_key_light"


def read_glb(data: bytes) -> tuple[dict, bytes | None]:
    magic, version, length = struct.unpack_from("<III", data, 0)
    if magic != _MAGIC or version != 2:
        raise ValueError("not a glTF 2.0 binary file")
    if length > len(data):
        raise ValueError("truncated GLB")
    off, gltf, binchunk = 12, None, None
    while off + 8 <= length:
        clen, ctype = struct.unpack_from("<II", data, off)
        chunk = data[off + 8: off + 8 + clen]
        if ctype == _JSON and gltf is None:
            gltf = json.loads(chunk.decode("utf-8"))
        elif ctype == _BIN and binchunk is None:
            binchunk = bytes(chunk)
        off += 8 + clen
    if gltf is None:
        raise ValueError("GLB has no JSON chunk")
    return gltf, binchunk


def write_glb(gltf: dict, binchunk: bytes | None) -> bytes:
    js = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    js += b" " * (-len(js) % 4)
    out = struct.pack("<II", len(js), _JSON) + js
    if binchunk is not None:
        b = binchunk + b"\x00" * (-len(binchunk) % 4)
        out += struct.pack("<II", len(b), _BIN) + b
    return struct.pack("<III", _MAGIC, 2, 12 + len(out)) + out


def quat_from_neg_z_to(direction) -> list[float]:
    """Quaternion (x, y, z, w) rotating the node's -Z axis (the way a glTF light shines) onto ``direction``."""
    a = np.array([0.0, 0.0, -1.0])
    b = np.asarray(direction, float)
    b = b / np.linalg.norm(b)
    dot = float(a @ b)
    if dot < -0.999999:  # opposite: any half turn about an axis perpendicular to -Z
        return [1.0, 0.0, 0.0, 0.0]
    q = np.array([*np.cross(a, b), 1.0 + dot])
    q /= np.linalg.norm(q)
    return [round(float(v), 7) for v in q]


def rotate(q, v) -> np.ndarray:
    x, y, z, w = q
    u = np.array([x, y, z])
    v = np.asarray(v, float)
    return 2 * (u @ v) * u + (w * w - u @ u) * v + 2 * w * np.cross(u, v)


def add_light_to_glb(src, dst, lighting: dict, intensity_scale: float = 1.0) -> dict:
    """Writes ``dst``: ``src`` with the estimate's key light (if any) and lighting extras. Returns the light."""
    gltf, binchunk = read_glb(Path(src).read_bytes())
    nodes = gltf.setdefault("nodes", [])
    scenes = gltf.setdefault("scenes", [{"nodes": []}])
    lights_ext = gltf.setdefault("extensions", {}).setdefault(_EXT, {"lights": []})
    lights = lights_ext.setdefault("lights", [])

    # remove an earlier Orbis light node (and its light) so a re-run replaces it
    old = [i for i, n in enumerate(nodes) if n.get("name") == _NODE_NAME]
    for i in old:
        li = nodes[i].get("extensions", {}).get(_EXT, {}).get("light")
        nodes[i] = {"name": _NODE_NAME + "_removed"}  # keep indices stable for other references
        for s in scenes:
            s["nodes"] = [n for n in s.get("nodes", []) if n != i]
        if li is not None and li < len(lights) and lights[li].get("name") == _NODE_NAME:
            lights[li] = {"type": "directional", "name": _NODE_NAME + "_removed", "intensity": 0.0}

    light = None
    direction = lighting.get("key_direction") or []
    if lighting.get("key_kind") in ("sun", "area") and len(direction) == 3:
        light = {"type": "directional", "name": _NODE_NAME,
                 "color": [float(c) for c in (lighting.get("key_color") or [1.0, 1.0, 1.0])],
                 "intensity": round(float(lighting.get("gltf_intensity", 0.0)) * intensity_scale, 6)}
        lights.append(light)
        travel = -np.asarray(direction, float)  # light shines from the light towards the scene
        nodes.append({"name": _NODE_NAME, "rotation": quat_from_neg_z_to(travel),
                      "extensions": {_EXT: {"light": len(lights) - 1}}})
        for s in scenes:
            s.setdefault("nodes", []).append(len(nodes) - 1)
        used = gltf.setdefault("extensionsUsed", [])
        if _EXT not in used:
            used.append(_EXT)
    if not lights:
        gltf["extensions"].pop(_EXT, None)
        if not gltf["extensions"]:
            gltf.pop("extensions")
    extras = {"ambient_rgb": lighting.get("ambient_rgb"), "sh9_irradiance": lighting.get("sh9_irradiance"),
              "key_kind": lighting.get("key_kind"), "relative_units": True, "frame": "gltf_y_up",
              "light_intensity_unit": "ambient irradiance = 1"}
    for s in scenes:
        s.setdefault("extras", {})["orbis_lighting"] = extras
    Path(dst).write_bytes(write_glb(gltf, binchunk))
    return light or {}
