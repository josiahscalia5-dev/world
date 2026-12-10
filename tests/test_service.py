"""Engine service: world library, uploads, persistent job queue with real worker processes, and the HTTP API."""

import io
import time

import numpy as np
import pytest

from _orbis_fixtures import Harness, png_bytes, save_tiny_world
from orbis.service.jobs import JobQueue
from orbis.service.store import Conflict, Invalid, NotFound, TooLarge, UploadStore, WorldStore, read_json, write_json

V1 = "/api/v1"


@pytest.fixture
def harness(tmp_path):
    h = Harness(tmp_path / "home")
    yield h
    h.close()


def _import_tiny(h, tmp_path, name="tiny", prompt="a tiny test wall"):
    src = save_tiny_world(tmp_path / name, prompt)
    st, _, w = h.call("POST", f"{V1}/worlds/import", {"path": str(src), "title": name})
    assert st == 201, w
    return w


# ---- library and uploads ------------------------------------------------------------------------
def test_store_lifecycle_and_path_safety(tmp_path):
    s = WorldStore(tmp_path)
    rec = s.create("text2world", "  my room  ", inputs={"prompt": "x"})
    assert rec["status"] == "pending" and rec["title"] == "my room"
    assert [r["id"] for r in s.list()] == [rec["id"]]
    with pytest.raises(Conflict):
        s.delete(rec["id"])  # still being built
    (s.dir(rec["id"]) / "export").mkdir()
    (s.dir(rec["id"]) / "export" / "world.glb").write_bytes(b"glTF....")
    s.update(rec["id"], status="ready")
    assert s.resolve_file(rec["id"], "export/world.glb").name == "world.glb"
    for bad in ("../record.json", "export/../../x", "/etc/passwd", "C:/Windows/win.ini", ".record.json", "export//world.glb",
                "", "export/./world.glb", "missing.json"):
        with pytest.raises(NotFound):
            s.resolve_file(rec["id"], bad)
    with pytest.raises(NotFound):
        s.record("w_bad")
    with pytest.raises(NotFound):
        s.dir("../../etc")
    assert [f["path"] for f in s.files(rec["id"])] == ["export/world.glb"]
    s.update(rec["id"], status="failed")
    assert s.list() == [] and len(s.list(include_inactive=True)) == 1
    out = s.delete(rec["id"])
    assert out["deleted"] and (tmp_path / out["moved_to"]).is_dir() and not s.dir(rec["id"]).exists()


def test_import_world_folder_and_job_folder(tmp_path):
    s = WorldStore(tmp_path / "home")
    w1 = s.import_dir(save_tiny_world(tmp_path / "plain"))
    assert w1["status"] == "ready" and (s.dir(w1["id"]) / "world" / "world.json").is_file()
    job = tmp_path / "job"
    save_tiny_world(job / "world")
    (job / "export").mkdir()
    (job / "export" / "manifest.json").write_text('{"files": {"textured_mesh_glb": "world.glb"}, "stats": {"gaussians": 768}}')
    (job / "report.json").write_text('{"status": "ok", "models_used": [{"name": "moge2-vits", "license": "MIT"}]}')
    w2 = s.import_dir(job, "from a job")
    summ = s.summary(w2["id"])
    assert summ["title"] == "from a job" and summ["stats"]["gaussians"] == 768
    assert summ["report"]["models_used"][0]["license"] == "MIT"
    with pytest.raises(Invalid):
        s.import_dir(tmp_path / "nothing-here")


def test_upload_checks_type_content_and_size(tmp_path):
    u = UploadStore(tmp_path, max_bytes=200_000)
    data = png_bytes()
    rec = u.save_stream(io.BytesIO(data), len(data), "../../evil name.PNG")
    assert rec["media"] == "image" and rec["filename"] == "evil_name.PNG" and u.path(rec["id"]).read_bytes() == data
    with pytest.raises(Invalid):
        u.save_stream(io.BytesIO(b"not a png at all"), 16, "x.png")  # wrong content for the extension
    with pytest.raises(Invalid):
        u.save_stream(io.BytesIO(b"MZ\x90\x00"), 4, "tool.exe")
    with pytest.raises(Invalid):
        u.save_stream(io.BytesIO(data[:10]), len(data), "short.png")  # body ended early
    with pytest.raises(TooLarge):
        u.save_stream(io.BytesIO(b""), 300_000, "big.png")
    mp4 = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 100
    assert u.save_stream(io.BytesIO(mp4), len(mp4), "clip.mp4")["media"] == "video"
    assert len([p for p in (tmp_path / "uploads").iterdir()]) == 2  # failed uploads leave nothing behind


def test_queue_marks_interrupted_jobs_failed_on_restart(tmp_path):
    store, uploads = WorldStore(tmp_path), UploadStore(tmp_path)
    w = store.create("text2world", "half built")
    write_json(tmp_path / "jobs" / "j_20261210_120000_abcdef.json",
               {"id": "j_20261210_120000_abcdef", "type": "text2world", "status": "running", "world_id": w["id"],
                "request": {}, "created_at": 1.0, "started_at": 2.0, "finished_at": None, "estimate": None})
    write_json(tmp_path / "jobs" / "j_20261210_120001_abcdef.json",
               {"id": "j_20261210_120001_abcdef", "type": "export", "status": "queued", "world_id": None,
                "request": {}, "created_at": 3.0, "started_at": None, "finished_at": None, "estimate": None})
    q = JobQueue(tmp_path, store, uploads)
    assert q.get("j_20261210_120000_abcdef")["status"] == "failed"
    assert "interrupted" in q.get("j_20261210_120000_abcdef")["error"]
    assert store.record(w["id"])["status"] == "failed"
    assert q.get("j_20261210_120001_abcdef")["status"] == "queued"  # queued jobs survive a restart


# ---- HTTP API with real worker processes ----------------------------------------------------------
def test_api_export_job_end_to_end(harness, tmp_path):
    h = harness
    st, _, health = h.call("GET", f"{V1}/health")
    assert st == 200 and health["status"] == "ok"
    st, _, doc = h.call("GET", f"{V1}/openapi.json")
    assert st == 200 and f"{V1}/jobs" in doc["paths"] and "Text2WorldJob" in doc["components"]["schemas"]
    w = _import_tiny(h, tmp_path)
    st, _, job = h.call("POST", f"{V1}/jobs", {"type": "export", "world_id": w["id"],
                                                "formats": ["glb", "ply", "splat", "web", "camera"]})
    assert st == 202 and job["status"] == "queued" and job["world_id"] == w["id"]
    job = h.wait_job(job["id"])
    assert job["status"] == "succeeded", job
    assert {"textured_mesh_glb", "gaussian_splats_ply", "web_splat_viewer"} <= set(job["result"]["export_files"])
    st, _, log = h.call("GET", f"{V1}/jobs/{job['id']}/log")
    assert st == 200 and "[stage-start] export" in log["text"] and log["next_offset"] == log["size"]
    st, _, world = h.call("GET", f"{V1}/worlds/{w['id']}")
    paths = {f["path"] for f in world["files"]}
    assert {"export/world.glb", "export/world.ply", "export/web/index.html", "export/web/world.bin"} <= paths
    assert world["viewer_urls"]["splats"].endswith("/export/web/index.html")
    assert world["last_job"]["id"] == job["id"]
    st, hd, glb = h.call("GET", world["viewer_urls"]["splats"].replace("web/index.html", "world.glb"))
    assert st == 200 and glb[:4] == b"glTF" and hd["Content-Type"] == "model/gltf-binary"
    st, hd, part = h.call("GET", f"{world['files_base']}/export/world.glb", headers={"Range": "bytes=0-3"})
    assert st == 206 and part == b"glTF" and hd["Content-Range"].startswith("bytes 0-3/")
    st, hd, _ = h.call("HEAD", f"{world['files_base']}/export/world.glb")
    assert st == 200 and int(hd["Content-Length"]) == len(glb)
    st, _, viewer = h.call("GET", world["viewer_urls"]["splats"])
    assert st == 200 and b"world.bin" in viewer
    st, _, err = h.call("GET", f"{world['files_base']}/..%2Frecord.json")
    assert st == 404 and err["error"]["code"] == "not_found"


def test_api_validation_errors_and_cors(harness, tmp_path):
    h = harness
    st, _, e = h.call("POST", f"{V1}/jobs", {"type": "text2world", "prompt": "ab"})
    assert st == 400 and e["error"]["code"] == "invalid_request" and e["error"]["details"]
    st, _, e = h.call("POST", f"{V1}/jobs", {"type": "teleport"})
    assert st == 400
    st, _, e = h.call("POST", f"{V1}/jobs", {"type": "image2world", "upload_id": "u_20261210_000000_abcdef"})
    assert st == 404
    st, _, e = h.call("POST", f"{V1}/jobs", {"type": "edit", "world_id": "w_20261210_000000_abcdef", "op": "remove",
                                              "select": "sofa"})
    assert st == 404
    st, _, e = h.call("POST", f"{V1}/jobs", {"type": "edit", "world_id": "w_20261210_000000_abcdef", "op": "remove"})
    assert st == 400 and "select" in str(e)  # needs a selection
    st, _, e = h.call("POST", f"{V1}/jobs", raw=b"{nope", headers={"Content-Type": "application/json"})
    assert st == 400 and e["error"]["code"] == "invalid_json"
    st, _, e = h.call("GET", f"{V1}/teleport")
    assert st == 404
    st, _, e = h.call("DELETE", f"{V1}/health")
    assert st == 405
    st, hd, _ = h.call("OPTIONS", f"{V1}/jobs", headers={"Origin": "http://localhost:3000",
                                                          "Access-Control-Request-Method": "POST",
                                                          "Access-Control-Request-Private-Network": "true"})
    assert st == 204 and hd["Access-Control-Allow-Origin"] == "http://localhost:3000"
    assert hd["Access-Control-Allow-Private-Network"] == "true"
    st, hd, _ = h.call("GET", f"{V1}/health", headers={"Origin": "https://evil.example"})
    assert st == 200 and "Access-Control-Allow-Origin" not in hd
    up = png_bytes()
    st, _, rec = h.call("POST", f"{V1}/uploads?filename=room.png", raw=up, headers={"Content-Type": "image/png"})
    assert st == 201 and rec["media"] == "image"
    st, _, e = h.call("POST", f"{V1}/jobs", {"type": "video2world", "upload_id": rec["id"]})
    assert st == 400 and "needs a video" in e["error"]["message"]
    w = _import_tiny(h, tmp_path)
    st, _, e = h.call("PATCH", f"{V1}/worlds/{w['id']}", {"title": "Renamed", "tags": ["test"]})
    assert st == 200 and e["title"] == "Renamed" and e["tags"] == ["test"]
    st, _, e = h.call("DELETE", f"{V1}/worlds/{w['id']}")
    assert st == 200 and e["deleted"]
    st, _, e = h.call("GET", f"{V1}/worlds/{w['id']}")
    assert st == 404


def test_edit_job_writes_a_new_world_and_keeps_the_parent(harness, tmp_path):
    h = harness
    w = _import_tiny(h, tmp_path)
    box = [-5, -5, 0, 0, 5, 5]  # the left half of the wall (x <= 0)
    st, _, job = h.call("POST", f"{V1}/jobs", {"type": "edit", "world_id": w["id"], "op": "move", "box": box,
                                                "translate": [0.0, 0.0, 0.5], "export": False})
    assert st == 202 and job["world_id"] != w["id"] and job["parent_world_id"] == w["id"]
    job = h.wait_job(job["id"])
    assert job["status"] == "succeeded", job
    st, _, child = h.call("GET", f"{V1}/worlds/{job['world_id']}")
    assert child["status"] == "ready" and child["parent_id"] == w["id"] and child["kind"] == "edit"
    home = tmp_path / "home" / "worlds"
    before = np.load(home / w["id"] / "world" / "gaussians.npz")["means"]
    after = np.load(home / job["world_id"] / "world" / "gaussians.npz")["means"]
    moved = before[:, 0] <= 0
    assert np.allclose(after[moved, 2], before[moved, 2] + 0.5) and np.allclose(after[~moved], before[~moved])
    assert np.allclose(np.load(home / w["id"] / "world" / "gaussians.npz")["means"], before)  # parent untouched
    st, _, job2 = h.call("POST", f"{V1}/jobs", {"type": "edit", "world_id": w["id"], "op": "remove",
                                                 "box": [50, 50, 50, 60, 60, 60], "export": False})
    job2 = h.wait_job(job2["id"])
    assert job2["status"] == "failed" and "changed nothing" in job2["error"]  # an empty selection is an error
    st, _, worlds = h.call("GET", f"{V1}/worlds")
    assert job2["world_id"] not in {x["id"] for x in worlds["worlds"]}  # failed worlds are hidden by default
    st, _, worlds = h.call("GET", f"{V1}/worlds?all=1")
    assert job2["world_id"] in {x["id"] for x in worlds["worlds"]}


def test_cancel_stops_a_running_job_and_a_queued_one(harness, tmp_path):
    h = harness
    w = _import_tiny(h, tmp_path)
    long = {"type": "render_path", "world_id": w["id"], "path": "orbit", "frames": 1440, "fps": 24}
    st, _, j1 = h.call("POST", f"{V1}/jobs", long)
    st, _, j2 = h.call("POST", f"{V1}/jobs", long)
    t0 = time.time()
    while time.time() - t0 < 240:
        st, _, cur = h.call("GET", f"{V1}/jobs/{j1['id']}")
        st, _, log = h.call("GET", f"{V1}/jobs/{j1['id']}/log")
        if cur["status"] == "running" and "[stage-start] render" in log["text"]:
            break
        time.sleep(0.5)
    assert cur["status"] == "running" and cur["progress"]["stage"] == "render"
    st, _, q2 = h.call("POST", f"{V1}/jobs/{j2['id']}/cancel")
    assert st == 200 and q2["status"] == "cancelled" and q2["error"] == "cancelled before it started"
    st, _, c1 = h.call("POST", f"{V1}/jobs/{j1['id']}/cancel")
    assert st == 200 and c1["status"] == "cancelled" and c1["exit_code"] is not None
    st, _, e = h.call("POST", f"{V1}/jobs/{j1['id']}/cancel")
    assert st == 409


def test_token_protects_the_api_and_signs_file_paths(tmp_path):
    h = Harness(tmp_path / "home", token="s3cret")
    try:
        auth = {"Authorization": "Bearer s3cret"}
        assert h.call("GET", f"{V1}/health")[0] == 200
        assert h.call("GET", f"{V1}/openapi.json")[0] == 200
        assert h.call("GET", f"{V1}/worlds")[0] == 401
        assert h.call("GET", f"{V1}/worlds", headers={"Authorization": "Bearer wrong"})[0] == 401
        src = save_tiny_world(tmp_path / "tiny")
        st, _, w = h.call("POST", f"{V1}/worlds/import", {"path": str(src)}, headers=auth)
        assert st == 201 and "/files~" in w["files_base"]
        st, _, job = h.call("POST", f"{V1}/jobs", {"type": "export", "world_id": w["id"], "formats": ["ply"]},
                            headers=auth)
        assert h.wait_job(job["id"], headers=auth)["status"] == "succeeded"
        assert h.call("GET", f"{w['files_base']}/export/world.ply")[0] == 200  # signed path, no header
        assert h.call("GET", f"{V1}/worlds/{w['id']}/files/export/world.ply")[0] == 401  # unsigned, no header
        assert h.call("GET", f"{V1}/worlds/{w['id']}/files~{'0' * 32}/export/world.ply")[0] == 401  # bad signature
        assert h.call("GET", f"{V1}/worlds?access_token=s3cret")[0] == 200
    finally:
        h.close()


def test_estimate_and_budget_limit_come_from_the_engine(tmp_path):
    cfg = tmp_path / "tight.yaml"
    cfg.write_text("budget:\n  max_compute_minutes_per_job: 0.5\n")
    h = Harness(tmp_path / "home", config_path=str(cfg), start_worker=False)
    try:
        st, _, e = h.call("POST", f"{V1}/estimate", {"type": "image2world", "upload_id": "u_20261210_000000_abcdef",
                                                     "steps": 0})
        assert st == 200 and e["estimate"]["total_seconds"] > 0
        assert {s["stage"] for s in e["estimate"]["stages"]} >= {"geometry", "qc", "export"}
        st, _, e = h.call("POST", f"{V1}/estimate", {"type": "text2world", "prompt": "a cozy cabin", "steps": 40})
        assert st == 200 and e["within_budget"] is False and "limit" in e["reason"]
        st, _, e = h.call("POST", f"{V1}/jobs", {"type": "text2world", "prompt": "a cozy cabin", "steps": 40})
        assert st == 400 and e["error"]["code"] == "over_budget"
        st, _, caps = h.call("GET", f"{V1}/capabilities")
        assert st == 200 and caps["tasks"]["geometry"]["model"] and "text2world" in caps["jobs"]
        assert caps["spend"]["allow_paid"] is False and caps["assistant"]["planner"] == "rules"
    finally:
        h.close()


def test_postprocess_outputs_and_bundle_save_and_restore(harness, tmp_path):
    """Duet's post-processing runs inside the engine service, and a world saved as one .orbisworld file comes back
    identical through the API (upload the bundle, then import it)."""
    h = harness
    w = _import_tiny(h, tmp_path)
    st, _, job = h.call("POST", f"{V1}/jobs", {"type": "export", "world_id": w["id"], "formats": ["glb", "ply", "panorama"]})
    job = h.wait_job(job["id"])
    assert job["status"] == "succeeded", job
    pp = job["result"]["postprocess"]
    assert set(pp) >= {"lighting", "navigation", "bundle", "seconds"}
    assert pp["bundle"]["file"] == "world.orbisworld" and pp["bundle"]["bytes"] > 0
    assert "error" in pp["lighting"] or "file" in pp["lighting"]  # a 32x24 toy view covers too little sky; never fatal
    st, _, world = h.call("GET", f"{V1}/worlds/{w['id']}")
    assert world["bundle"] == "world.orbisworld" and world["postprocess"]["bundle"]["file"] == "world.orbisworld"
    assert {"world.orbisworld", "postprocess.json"} <= {f["path"] for f in world["files"]}
    st, _, data = h.call("GET", f"{world['files_base']}/world.orbisworld")
    assert st == 200 and data[:4] == b"PK\x03\x04"
    st, _, up = h.call("POST", f"{V1}/uploads?filename=saved.orbisworld", raw=data)
    assert st == 201 and up["media"] == "bundle"
    st, _, restored = h.call("POST", f"{V1}/worlds/import", {"upload_id": up["id"], "title": "restored"})
    assert st == 201 and restored["status"] == "ready" and restored["title"] == "restored", restored
    home = tmp_path / "home" / "worlds"
    a = np.load(home / w["id"] / "world" / "gaussians.npz")["means"]
    b = np.load(home / restored["id"] / "world" / "gaussians.npz")["means"]
    assert np.array_equal(a, b)
    assert (home / restored["id"] / "report.json").is_file() or not (home / w["id"] / "report.json").is_file()
    st, _, bad = h.call("POST", f"{V1}/uploads?filename=broken.orbisworld", raw=data[: len(data) // 2])
    assert st == 201  # the zip header is fine...
    st, _, e = h.call("POST", f"{V1}/worlds/import", {"upload_id": bad["id"]})
    assert st == 400 and "bundle" in e["error"]["message"]  # ...but the checksums are not
    st, _, e = h.call("POST", f"{V1}/worlds/import", {"upload_id": up["id"], "path": "x"})
    assert st == 400  # exactly one source
