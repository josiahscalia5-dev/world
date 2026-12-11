"""TUM RGB-D loader (benchmarks/tum_rgbd.py) on a tiny fake sequence in the dataset's own file format."""
from pathlib import Path

import cv2
import numpy as np

from benchmarks.tum_rgbd import _quat_to_R, load_tum


def _fake_sequence(root: Path, n: int = 12) -> Path:
    seq = root / "rgbd_dataset_freiburg3_fake"
    (seq / "rgb").mkdir(parents=True)
    (seq / "depth").mkdir()
    rgb, dep, gt = ["# rgb"], ["# depth"], ["# timestamp tx ty tz qx qy qz qw"]
    for i in range(n):
        t = 100.0 + i / 30
        img = np.full((480, 640, 3), 40 + 10 * i, np.uint8)
        d = np.full((480, 640), 2.0 * 5000, np.uint16)
        d[:10] = 0  # no reading
        cv2.imwrite(str(seq / f"rgb/{t:.6f}.png"), img)
        cv2.imwrite(str(seq / f"depth/{t + 0.005:.6f}.png"), d)
        rgb.append(f"{t:.6f} rgb/{t:.6f}.png")
        dep.append(f"{t + 0.005:.6f} depth/{t + 0.005:.6f}.png")
        gt.append(f"{t + 0.003:.4f} {0.1 * i} 0 0 0 0 0 1")
    for name, rows in (("rgb.txt", rgb), ("depth.txt", dep), ("groundtruth.txt", gt)):
        (seq / name).write_text("\n".join(rows) + "\n")
    return seq


def test_quaternion_identity_and_turn():
    assert np.allclose(_quat_to_R(0, 0, 0, 1), np.eye(3))
    R = _quat_to_R(0, np.sin(np.pi / 4), 0, np.cos(np.pi / 4))  # 90 deg about y
    assert np.allclose(R @ [0, 0, 1], [1, 0, 0], atol=1e-9)


def test_load_pairs_frames_depth_and_pose(tmp_path):
    clip = load_tum(_fake_sequence(tmp_path), n=6, seconds=11 / 30, width=320)
    assert len(clip.frames) == 6
    assert clip.frames[0].shape == (240, 320, 3)
    assert clip.cams[0].width == 320 and clip.cams[0].height == 240
    assert np.isclose(clip.cams[0].K[0, 0], 535.4 / 2)
    d = clip.depths[0]
    assert np.isinf(d[0]).all()  # zero readings become "no depth"
    assert np.allclose(d[10:], 2.0)
    xs = [c.center[0] for c in clip.cams]
    assert np.all(np.diff(xs) > 0) and np.isclose(xs[-1], 1.1)
    assert clip.notes["source"].startswith("TUM RGB-D")
