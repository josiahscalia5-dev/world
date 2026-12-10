"""World bundles: round trip, tamper detection and unsafe archives."""

import json
import zipfile

import numpy as np
import pytest

from orbis.bundle import BundleError, bundle_info, pack_world, unpack_world, verify_bundle


@pytest.fixture
def job(tmp_path):
    w = tmp_path / "job" / "world"
    (w / "views").mkdir(parents=True)
    (w / "world.json").write_text(json.dumps({"meta": {"prompt": "a tea room", "scene_type": "interior"}, "views": []}))
    np.savez_compressed(w / "mesh.npz", verts=np.random.rand(50, 3).astype(np.float32), faces=np.zeros((10, 3), np.int64))
    (w / "views" / "000_depth.npz").write_bytes(b"x" * 1000)
    e = tmp_path / "job" / "export"
    e.mkdir()
    (e / "world.glb").write_bytes(b"glTF" + bytes(200))
    (e / "manifest.json").write_text("{}")
    (tmp_path / "job" / "report.json").write_text(json.dumps({"status": "ok"}))
    return tmp_path / "job"


def test_round_trip(job, tmp_path):
    out = tmp_path / "tea.orbisworld"
    m = pack_world(job / "world", out, note="test")
    assert set(m["files"]) == {"world/world.json", "world/mesh.npz", "world/views/000_depth.npz",
                               "export/world.glb", "export/manifest.json", "report.json"}
    assert verify_bundle(out)["ok"]
    info = bundle_info(out)
    assert info["prompt"] == "a tea room" and info["files"] == 6 and info["note"] == "test"
    world = unpack_world(out, tmp_path / "restored")
    for rel in m["files"]:
        assert (tmp_path / "restored" / rel).read_bytes() == (job / rel).read_bytes()
    assert world == tmp_path / "restored" / "world"
    with pytest.raises(BundleError, match="not empty"):
        unpack_world(out, tmp_path / "restored")
    unpack_world(out, tmp_path / "restored", overwrite=True)


def _rewrite(src, dst, edit):
    with zipfile.ZipFile(src) as zi, zipfile.ZipFile(dst, "w") as zo:
        for info in zi.infolist():
            data = zi.read(info)
            name, data = edit(info.filename, data)
            if name:
                zo.writestr(name, data)


@pytest.mark.parametrize("edit,problem", [
    (lambda n, d: (n, d[:-1] + b"y") if n == "world/views/000_depth.npz" else (n, d), "checksum"),
    (lambda n, d: (n, d + b"extra") if n == "export/world.glb" else (n, d), "size"),
    (lambda n, d: (None, d) if n == "world/mesh.npz" else (n, d), "missing"),
    (lambda n, d: ("../../evil.txt", d) if n == "report.json" else (n, d), "unsafe"),
])
def test_tampering_is_caught_and_nothing_is_written(job, tmp_path, edit, problem):
    good, bad = tmp_path / "g.orbisworld", tmp_path / "b.orbisworld"
    pack_world(job / "world", good)
    _rewrite(good, bad, edit)
    r = verify_bundle(bad)
    assert not r["ok"] and any(problem in p for p in r["problems"])
    with pytest.raises(BundleError):
        unpack_world(bad, tmp_path / "out")
    assert not (tmp_path / "out").exists() and not (tmp_path.parent / "evil.txt").exists()
    assert not list(tmp_path.glob(".unpack-*"))


def test_size_limit_and_non_bundles(job, tmp_path):
    out = tmp_path / "x.orbisworld"
    pack_world(job / "world", out)
    assert not verify_bundle(out, max_total_bytes=100)["ok"]
    with zipfile.ZipFile(tmp_path / "plain.zip", "w") as z:
        z.writestr("a.txt", "hi")
    with pytest.raises(BundleError, match="no bundle.json"):
        verify_bundle(tmp_path / "plain.zip")
    with pytest.raises(BundleError, match="not a saved world"):
        pack_world(tmp_path, tmp_path / "y.orbisworld")


def test_cli(job, tmp_path):
    from orbis.bundle.__main__ import main
    out = str(tmp_path / "c.orbisworld")
    assert main(["pack", str(job / "world"), out]) == 0
    assert main(["verify", out]) == 0 and main(["info", out]) == 0
    assert main(["unpack", out, str(tmp_path / "u")]) == 0
    assert (tmp_path / "u" / "world" / "world.json").is_file()


def test_truncated_or_non_zip_bundle_raises_bundle_error(job, tmp_path):
    bad = tmp_path / "x.orbisworld"
    bad.write_bytes(b"not a zip at all")
    for fn in (verify_bundle, bundle_info):
        with pytest.raises(BundleError):
            fn(bad)
    with pytest.raises(BundleError):
        unpack_world(bad, tmp_path / "out")
    # a real bundle cut in half
    world = job / "world"
    good = tmp_path / "good.orbisworld"
    pack_world(world, good)
    data = good.read_bytes()
    cut = tmp_path / "cut.orbisworld"
    cut.write_bytes(data[: len(data) // 2])
    with pytest.raises(BundleError):
        verify_bundle(cut)
