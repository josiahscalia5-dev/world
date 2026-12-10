"""Equirectangular 360° panorama export (Marble exports a 2560x1280 PNG; docs/PARITY.md)."""

import numpy as np

from orbis.camera import Camera
from orbis.export import panorama
from orbis.geometry.gaussians import GaussianCloud
from orbis.world import World

COLORS = {"front": (1, 0, 0), "right": (0, 1, 0), "back": (0, 0, 1), "left": (1, 1, 0), "up": (0, 1, 1), "down": (1, 0, 1)}


def _world(c2w=np.eye(4)):
    w = World()
    from types import SimpleNamespace
    w.views = [SimpleNamespace(camera=Camera(Camera.from_fov(60.0, 64, 48).K, c2w, 64, 48))]
    return w


def test_cube_faces_map_to_the_right_equirect_regions(monkeypatch):
    def fake_face(world, cam):  # paint each face by where its camera looks, in base-camera coordinates
        f = cam.forward
        name = {(0, 0, 1): "front", (1, 0, 0): "right", (0, 0, -1): "back", (-1, 0, 0): "left",
                (0, -1, 0): "up", (0, 1, 0): "down"}[tuple(int(round(x)) for x in f)]
        rgb = np.tile(np.asarray(COLORS[name], np.float32), (cam.height, cam.width, 1))
        return rgb, np.ones((cam.height, cam.width), np.float32)

    monkeypatch.setattr(panorama, "_render_face", fake_face)
    img, cov = panorama.render_equirect(_world(), width=256, height=128)
    assert img.shape == (128, 256, 3) and img.dtype == np.uint8 and cov == 1.0
    px = lambda u, v: tuple(int(round(c / 255)) for c in img[v, u])
    assert px(128, 64) == COLORS["front"]
    assert px(192, 64) == COLORS["right"]  # turning right = increasing u
    assert px(64, 64) == COLORS["left"]
    assert px(2, 64) == COLORS["back"] and px(253, 64) == COLORS["back"]
    assert px(128, 1) == COLORS["up"] and px(40, 1) == COLORS["up"]
    assert px(128, 126) == COLORS["down"]


def test_panorama_follows_the_keyframe_pose(monkeypatch):
    # rotate the keyframe 90 deg to the right: the panorama centre must look along world +x
    R = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], float)
    c2w = np.eye(4); c2w[:3, :3] = R; c2w[:3, 3] = [1.0, 2.0, 3.0]
    seen = []
    monkeypatch.setattr(panorama, "_render_face", lambda world, cam: seen.append(cam) or
                        (np.zeros((cam.height, cam.width, 3), np.float32), np.ones((cam.height, cam.width), np.float32)))
    panorama.render_equirect(_world(c2w), width=64, height=32)
    front = seen[0]
    assert np.allclose(front.forward, [1, 0, 0], atol=1e-9) and np.allclose(front.center, [1, 2, 3])


def test_real_splats_end_to_end():
    # a ring of red splats ahead (+z) and green splats behind (-z), 3 m away
    n = 400
    a = np.linspace(-0.6, 0.6, 20)
    yy, xx = np.meshgrid(a, a)
    front = np.stack([xx.ravel(), yy.ravel(), np.full(n, 3.0)], 1)
    back = front * np.array([1, 1, -1])
    g = GaussianCloud(means=np.concatenate([front, back]).astype(np.float32),
                      scales=np.full((2 * n, 3), 0.08, np.float32), quats=np.tile([1.0, 0, 0, 0], (2 * n, 1)).astype(np.float32),
                      opacities=np.ones(2 * n, np.float32),
                      colors=np.concatenate([np.tile([1.0, 0, 0], (n, 1)), np.tile([0, 1.0, 0], (n, 1))]).astype(np.float32),
                      view_id=np.zeros(2 * n, np.int32), pix=np.zeros(2 * n, np.int64), label=np.full(2 * n, -1, np.int16))
    w = _world()
    w.gaussians = g
    img, cov = panorama.render_equirect(w, width=128, height=64)
    assert img[32, 64, 0] > 150 and img[32, 64, 1] < 80  # red ahead
    assert img[32, 1, 1] > 150 and img[32, 1, 0] < 80  # green behind
    assert 0.0 < cov < 0.5  # most directions are empty in this toy world


def test_export_all_writes_the_panorama(tmp_path, monkeypatch):
    from orbis.export.exporters import export_all
    monkeypatch.setattr(panorama, "_render_face", lambda world, cam: (np.full((cam.height, cam.width, 3), 0.5, np.float32),
                                                                       np.ones((cam.height, cam.width), np.float32)))
    man = export_all(_world(), tmp_path, formats=("panorama",), pano_size=(128, 64))
    assert man["files"]["panorama_equirect"] == "panorama.png"
    assert man["export_report"]["panorama"] == {"width": 128, "height": 64, "coverage": 1.0}
    from PIL import Image
    assert Image.open(tmp_path / "panorama.png").size == (128, 64)


def test_full_size_faces_with_more_than_32767_samples(monkeypatch):
    # cv2.remap asserts on maps with >= 32767 rows (STATUS §8); a 2560x1280 panorama has ~550k per face
    monkeypatch.setattr(panorama, "_render_face", lambda world, cam: (np.full((cam.height, cam.width, 3), 0.25, np.float32),
                                                                       np.ones((cam.height, cam.width), np.float32)))
    img, cov = panorama.render_equirect(_world(), width=1024, height=512)
    assert img.shape == (512, 1024, 3) and cov == 1.0 and abs(int(img[256, 512, 0]) - 64) <= 1
