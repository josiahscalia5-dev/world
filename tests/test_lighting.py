"""Lighting estimation from panoramas and the KHR_lights_punctual GLB writer (synthetic data, no models)."""

import json
import struct

import numpy as np
import pytest

from orbis.lighting import add_light_to_glb, estimate_lighting, read_glb, sh9_irradiance_at
from orbis.lighting.estimate import cv_to_gltf, equirect_directions_cv, linear_to_srgb
from orbis.lighting.gltf import quat_from_neg_z_to, rotate, write_glb

W, H = 512, 256


def angle_deg(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1))))


def pano_from_radiance(fn):
    """Builds a uint8 sRGB panorama from a radiance function of glTF-frame directions."""
    d = cv_to_gltf(equirect_directions_cv(W, H))
    lin = fn(d)
    return (np.clip(linear_to_srgb(lin), 0, 1) * 255 + 0.5).astype(np.uint8)


def sunny(sun_dir, sun_rgb=(1.0, 0.95, 0.8), sky=(0.10, 0.14, 0.22), radius_deg=4.0):
    s = np.asarray(sun_dir, float) / np.linalg.norm(sun_dir)

    def fn(d):
        lin = np.broadcast_to(np.array(sky), d.shape).copy()
        lin[d @ s > np.cos(np.radians(radius_deg))] = sun_rgb
        return lin
    return fn


@pytest.mark.parametrize("sun", [(0.3, 0.8, -0.5), (-0.6, 0.4, 0.7), (0.0, 0.95, 0.31)])
def test_sun_direction_kind_and_colour(sun):
    est = estimate_lighting(pano_from_radiance(sunny(sun)))
    assert est.key_kind == "sun"
    assert angle_deg(est.key_direction, sun) < 2.0
    assert est.key_color[0] >= est.key_color[2]          # warm sun
    assert est.ambient_rgb[2] > est.ambient_rgb[0]        # blue sky
    assert est.coverage > 0.99 and est.clipped_share == 1.0
    assert est.key_to_ambient > 0 and est.gltf_intensity == 1.0 and any("heuristic" in n for n in est.notes)


def test_window_is_area_light():
    win = np.array([1.0, 0.1, 0.0])
    win /= np.linalg.norm(win)

    def fn(d):
        lin = np.full(d.shape, 0.05)
        lin[d @ win > np.cos(np.radians(25))] = 0.7
        return lin
    est = estimate_lighting(pano_from_radiance(fn), top_share=0.06)
    assert est.key_kind == "area" and angle_deg(est.key_direction, win) < 3.0


def test_even_light_is_diffuse_and_sh_matches_pi_L():
    est = estimate_lighting(pano_from_radiance(lambda d: np.full(d.shape, 0.4)))
    assert est.key_kind == "diffuse"
    L = 0.4  # linear radiance after the sRGB round trip, to 8-bit precision
    normals = np.array([[0, 1, 0], [0, -1, 0], [1, 0, 0], [0, 0, 1]], float)
    E = sh9_irradiance_at(np.array(est.sh9_irradiance), normals)
    assert np.allclose(E, np.pi * L, rtol=0.02)


def test_sh_irradiance_is_brighter_facing_the_sky():
    est = estimate_lighting(pano_from_radiance(lambda d: np.where(d[..., 1:2] > 0, 0.8, 0.05) * np.ones(3)))
    up, down = sh9_irradiance_at(np.array(est.sh9_irradiance), np.array([[0, 1, 0], [0, -1, 0]], float))
    assert up.mean() > 3 * down.mean()


def test_black_pixels_are_unknown_not_dark():
    pano = pano_from_radiance(sunny((0.2, 0.9, 0.3)))
    pano[H // 2 + 40:] = 0  # the renderer leaves uncovered directions black
    est = estimate_lighting(pano)
    assert 0.2 < est.coverage < 0.9 and any("covers" in n for n in est.notes)
    assert angle_deg(est.key_direction, (0.2, 0.9, 0.3)) < 2.5
    with pytest.raises(ValueError, match="too little"):
        estimate_lighting(np.zeros((H, W, 3), np.uint8))


# ---- GLB ------------------------------------------------------------------------------------
def tiny_glb(path, extra_nodes=0):
    binchunk = struct.pack("<9f", 0, 0, 0, 1, 0, 0, 0, 1, 0)
    gltf = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}],
            "nodes": [{"mesh": 0}] + [{"name": f"n{i}"} for i in range(extra_nodes)],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
            "buffers": [{"byteLength": len(binchunk)}],
            "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(binchunk)}],
            "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                           "min": [0, 0, 0], "max": [1, 1, 0]}]}
    path.write_bytes(write_glb(gltf, binchunk))
    return binchunk


def test_quaternion_points_the_light():
    for t in [(0, -1, 0), (1, 0, 0), (0.3, -0.8, 0.5), (0, 0, -1), (0, 0, 1)]:
        q = quat_from_neg_z_to(t)
        assert np.allclose(rotate(q, [0, 0, -1]), np.asarray(t) / np.linalg.norm(t), atol=1e-6)


def test_add_light_to_glb_round_trip_and_rerun(tmp_path):
    src, dst = tmp_path / "world.glb", tmp_path / "world_lit.glb"
    binchunk = tiny_glb(src)
    est = estimate_lighting(pano_from_radiance(sunny((0.3, 0.8, -0.5)))).to_dict()
    light = add_light_to_glb(src, dst, est)
    gltf, b2 = read_glb(dst.read_bytes())
    assert b2 == binchunk and src.read_bytes()[:4] == b"glTF"
    assert "KHR_lights_punctual" in gltf["extensionsUsed"]
    lights = gltf["extensions"]["KHR_lights_punctual"]["lights"]
    assert lights[-1]["type"] == "directional" and lights[-1]["intensity"] == light["intensity"] > 0
    node = gltf["nodes"][gltf["scenes"][0]["nodes"][-1]]
    shine = rotate(node["rotation"], [0, 0, -1])
    assert angle_deg(-shine, est["key_direction"]) < 0.01
    assert gltf["scenes"][0]["extras"]["orbis_lighting"]["key_kind"] == "sun"
    assert len(dst.read_bytes()) % 4 == 0
    # a second run on the lit file replaces the light rather than adding another
    add_light_to_glb(dst, tmp_path / "again.glb", est)
    g3, _ = read_glb((tmp_path / "again.glb").read_bytes())
    active = [n for n in g3["nodes"] if n.get("name") == "orbis_key_light"]
    assert len(active) == 1 and len(g3["scenes"][0]["nodes"]) == 2


def test_diffuse_scene_gets_extras_but_no_light(tmp_path):
    src, dst = tmp_path / "w.glb", tmp_path / "o.glb"
    tiny_glb(src)
    est = estimate_lighting(pano_from_radiance(lambda d: np.full(d.shape, 0.3))).to_dict()
    assert add_light_to_glb(src, dst, est) == {}
    gltf, _ = read_glb(dst.read_bytes())
    assert "extensionsUsed" not in gltf and "orbis_lighting" in gltf["scenes"][0]["extras"]


def test_cli_writes_lighting_json_and_lit_glb(tmp_path):
    from PIL import Image

    from orbis.lighting.__main__ import main
    Image.fromarray(pano_from_radiance(sunny((0.1, 0.9, 0.4)))).save(tmp_path / "panorama.png")
    tiny_glb(tmp_path / "world.glb")
    assert main([str(tmp_path)]) == 0
    data = json.loads((tmp_path / "lighting.json").read_text())
    assert data["key_kind"] == "sun" and (tmp_path / "world_lit.glb").is_file()
    assert main([str(tmp_path / "missing")]) == 2


def test_single_view_world_gets_no_false_sun():
    # COORDINATION finding 1: only a small patch of the sphere is visible (like a one-view world)
    pano = pano_from_radiance(sunny((0.0, 0.2, -0.98), radius_deg=6))  # bright, clipped, in view
    h, w = pano.shape[:2]
    valid = np.zeros((h, w), bool)
    valid[int(h * 0.35):int(h * 0.65), int(w * 0.40):int(w * 0.60)] = True
    est = estimate_lighting(pano, valid=valid)
    assert est.coverage < 0.3
    assert est.key_kind == "diffuse" and any("not used" in n for n in est.notes)
    assert 0 < est.confidence < 0.5


def test_weak_key_is_diffuse_and_confidence_tracks_coverage():
    pano = pano_from_radiance(sunny((0.3, 0.8, -0.5), sky=(0.30, 0.30, 0.30), sun_rgb=(0.36, 0.36, 0.36)))
    est = estimate_lighting(pano)
    assert est.key_kind == "diffuse"
    strong = estimate_lighting(pano_from_radiance(sunny((0.3, 0.8, -0.5))))
    assert strong.key_kind == "sun" and strong.confidence > 0.9
