"""The Orbis assistant turns plain-English requests into real engine-service jobs."""

import io

import pytest

from _orbis_fixtures import png_bytes, save_tiny_world
from orbis.service.api import OrbisService
from orbis.service.assistant import Assistant


@pytest.fixture
def svc(tmp_path):
    s = OrbisService(tmp_path / "home", start_worker=False, quiet=True, confirm_seconds=120)
    yield s
    s.close()


def _tiny(svc, tmp_path, name="wall"):
    return svc.store.import_dir(save_tiny_world(tmp_path / name, f"a tiny test {name}"), f"the {name} world")


def _job(svc, out):
    return svc.queue.get(out["job_id"])


def test_planner_understands_the_command_families():
    a = Assistant.__new__(Assistant)
    cases = {
        "create a world of a cozy cabin interior with a fireplace": ("text2world", {"prompt": "a cozy cabin interior with a fireplace"}),
        "Please build me a medieval castle courtyard at sunset with 12 steps": ("text2world", {"prompt": "medieval castle courtyard at sunset", "steps": 12}),
        "quick draft: a sunlit greenhouse": ("text2world", {"prompt": "a sunlit greenhouse", "steps": 0}),
        "remove the chair from the world": ("edit", {"op": "remove", "select": "chair"}),
        "move the sofa left by 50 cm": ("edit", {"op": "move", "select": "sofa", "translate": [-0.5, 0.0, 0.0]}),
        "move the lamp up": ("edit", {"op": "move", "select": "lamp", "translate": [0.0, -0.5, 0.0]}),
        "make the table red": ("edit", {"op": "recolor", "select": "table", "rgb": [1.0, 0.15, 0.15]}),
        "paint the walls light blue": ("edit", {"op": "recolor", "select": "walls", "rgb": [0.6, 0.675, 1.0]}),
        "make the rug dark green": ("edit", {"op": "recolor", "select": "rug", "rgb": [0.11, 0.44, 0.1375]}),
        "regenerate the lamp as a brass floor lamp": ("edit", {"op": "regenerate", "select": "lamp", "prompt": "a brass floor lamp"}),
        "export it as glb and godot": ("export", {"formats": ["glb", "godot"]}),
        "render a 2 second orbit video": ("render_path", {"path": "orbit", "frames": 48}),
        "expand the world by 6 steps": ("expand", {"steps": 6}),
        "evaluate the world": ("evaluate", {}),
        "list my worlds": ("list", {}),
        "what's the status?": ("status", {"job_id": None}),
        "cancel": ("cancel", {"job_id": None}),
        "delete the world": ("refuse_delete", {}),
        "help": ("help", {}),
    }
    for msg, (tool, args) in cases.items():
        p = a.plan(msg)
        assert p is not None and p.tool == tool, msg
        for k, v in args.items():
            assert p.args.get(k) == v, (msg, k, p.args)
    assert a.plan("what is the weather in Paris") is None
    assert a.plan("make a red barn in a field").tool == "text2world"  # a colour word alone is not an edit
    p = a.plan("turn this photo into a world, it is a cozy living room", upload_media="image")
    assert p.tool == "image2world" and p.args["prompt"] == "it is a cozy living room"
    assert a.plan("turn this clip into a world", upload_media="video").tool == "video2world"


def test_long_generation_waits_for_confirmation(svc):
    out = svc.assistant.handle("create a world of a cozy cabin interior with a fireplace", "s1")
    assert out["requires_confirmation"] and out["estimate"]["total_seconds"] > 120 and "job_id" not in out
    assert svc.queue.list() == []  # nothing started before the yes
    out = svc.assistant.handle("yes", "s1")
    job = _job(svc, out)
    assert job["type"] == "text2world" and job["request"]["prompt"] == "a cozy cabin interior with a fireplace"
    assert job["status"] == "queued" and out["context"]["last_job_id"] == job["id"]
    assert svc.store.record(job["world_id"])["status"] == "pending"
    out = svc.assistant.handle("build a sunny beach", "s1")
    assert out["requires_confirmation"]
    out = svc.assistant.handle("no", "s1")
    assert "won't" in out["reply"] and out["pending"] is None and len(svc.queue.list()) == 1
    out = svc.assistant.handle("build a quiet library", "s1")
    out = svc.assistant.handle("anything", "s1", confirm=True)  # the API's confirm flag works like "yes"
    assert _job(svc, out)["request"]["prompt"] == "quiet library"


def test_edits_exports_and_renders_target_the_right_world(svc, tmp_path):
    w = _tiny(svc, tmp_path)
    out = svc.assistant.handle("export it as glb and ply", "s2")
    job = _job(svc, out)
    assert job["type"] == "export" and job["world_id"] == w["id"] and job["request"]["formats"] == ["glb", "ply"]
    out = svc.assistant.handle("move the wall left by 20 cm", "s2")
    job = _job(svc, out)
    assert job["type"] == "edit" and job["request"]["translate"] == [-0.2, 0.0, 0.0] and job["parent_world_id"] == w["id"]
    out = svc.assistant.handle("make the wall blue", "s2")
    assert _job(svc, out)["request"]["rgb"] == [0.2, 0.35, 1.0]
    out = svc.assistant.handle("regenerate the wall as a brick wall", "s2")
    assert out["requires_confirmation"]  # regenerate loads the inpainting model
    out = svc.assistant.handle("go ahead", "s2")
    assert _job(svc, out)["request"]["op"] == "regenerate"
    out = svc.assistant.handle("render a look-around video", "s2")
    assert _job(svc, out)["request"]["path"] == "look-around"
    out = svc.assistant.handle("status", "s2")
    assert out["job_id"] in out["reply"] and "waiting" in out["reply"]
    out = svc.assistant.handle("cancel", "s2")
    assert svc.queue.get(out["job_id"])["status"] == "cancelled"
    out = svc.assistant.handle("describe the world", "s2")
    assert w["id"] in out["reply"] and out["actions"][0]["tool"] == "describe_world"
    out = svc.assistant.handle("list my worlds", "s2")
    assert w["id"] in out["reply"]


def test_world_references_and_clarifications(svc, tmp_path):
    out = svc.assistant.handle("remove the chair", "s3")
    assert "no finished worlds" in out["reply"]
    w1 = _tiny(svc, tmp_path, "garden")
    w2 = _tiny(svc, tmp_path, "kitchen")
    out = svc.assistant.handle("remove the chair", "s4")
    assert "Which world?" in out["reply"] and "job_id" not in out
    out = svc.assistant.handle(f"remove the chair from {w1['id']}", "s4")
    assert _job(svc, out)["parent_world_id"] == w1["id"] and _job(svc, out)["request"]["select"] == "chair"
    out = svc.assistant.handle("export the kitchen world as ply", "s5")
    assert _job(svc, out)["world_id"] == w2["id"]
    # the session remembers the last world across assistant instances (it is stored on disk)
    again = Assistant(svc.queue, svc.store, svc.uploads, svc.home)
    out = again.handle("evaluate it", "s5")
    assert _job(svc, out)["world_id"] == w2["id"]
    out = svc.assistant.handle("delete the world", "s5")
    assert "don't delete" in out["reply"] and svc.store.record(w2["id"])["status"] == "ready"
    out = svc.assistant.handle("what is the weather in Paris", "s5")
    assert out["understood"] is False and "help" in out["reply"]


def test_photo_upload_starts_image_to_world(svc):
    data = png_bytes()
    up = svc.uploads.save_stream(io.BytesIO(data), len(data), "living-room.png")
    out = svc.assistant.handle("turn this photo into a world, it is a cozy living room", "s6", upload_id=up["id"])
    if out["requires_confirmation"]:  # depends on the timings measured on this machine
        out = svc.assistant.handle("yes", "s6")
    job = _job(svc, out)
    assert job["type"] == "image2world" and job["request"]["upload_id"] == up["id"]
    assert job["request"]["prompt"] == "it is a cozy living room"
    out = svc.assistant.handle("turn this video into a world", "s6", upload_id=up["id"])
    if out["requires_confirmation"]:
        out = svc.assistant.handle("yes", "s6")
    assert _job(svc, out)["type"] == "image2world"  # the upload's real content decides, not the word used


def test_a_saved_world_upload_is_restored(svc, tmp_path):
    from orbis.bundle import pack_world
    w = _tiny(svc, tmp_path, "attic")
    pack_world(svc.store.dir(w["id"]) / "world", tmp_path / "attic.orbisworld")
    data = (tmp_path / "attic.orbisworld").read_bytes()
    up = svc.uploads.save_stream(io.BytesIO(data), len(data), "attic.orbisworld")
    out = svc.assistant.handle("open this saved world", "s7", upload_id=up["id"])
    assert out["world_id"] != w["id"] and svc.store.record(out["world_id"])["status"] == "ready"
    assert out["context"]["last_world_id"] == out["world_id"]
