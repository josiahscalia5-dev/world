"""Job service: validation, command line, store, worker and HTTP API.

The engine itself is replaced by a tiny fake process so these tests need no models and run in seconds.
"""

import base64
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from orbis.jobservice import JobStore, ValidationError, Worker, build_command, validate_request
from orbis.jobservice.api import OrbisService

FAKE = r"""
import json, os, sys, time
mode, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
print("fake engine starting", flush=True)
if mode == "sleep":
    time.sleep(30)
rep = {"job_id": "fake-1", "status": "ok", "spend_usd": 0.0, "actual_seconds": 0.1,
       "qc": {"gate": {"pass": mode != "gatefail"}},
       "export": {"files": {"textured_mesh_glb": "world.glb"}}}
if mode == "error":
    rep = {"status": "error", "error": "RuntimeError: boom"}
os.makedirs(os.path.join(out, "export"), exist_ok=True)
open(os.path.join(out, "export", "world.glb"), "wb").write(b"glTF-fake")
open(os.path.join(out, "report.json"), "w").write(json.dumps(rep))
sys.exit(1 if mode == "error" else 0)
"""


def fake_command(tmp_path):
    script = tmp_path / "fake_engine.py"
    script.write_text(FAKE)

    def cmd(kind, params, job_dir):
        mode = params.get("prompt", "ok") if kind == "text2world" else "ok"
        return [sys.executable, "-I", str(script), mode, str(Path(job_dir) / "world")]
    return cmd


def wait_for(store, job_id, states=("done", "failed", "cancelled", "interrupted"), timeout=20):
    t = time.time()
    while time.time() - t < timeout:
        j = store.get(job_id)
        if j["status"] in states:
            return j
        time.sleep(0.05)
    raise AssertionError(f"job stayed {store.get(job_id)['status']}")


# ---- validation and command line -----------------------------------------------------------
def test_validate_text2world():
    kind, params, uploads = validate_request({"kind": "text2world", "prompt": "  a cozy room ", "steps": 4, "seed": 7})
    assert kind == "text2world" and params == {"prompt": "a cozy room", "steps": 4, "seed": 7} and uploads == {}


@pytest.mark.parametrize("body,msg", [
    ({"kind": "nope"}, "kind"),
    ({"kind": "text2world"}, "prompt"),
    ({"kind": "text2world", "prompt": "x", "steps": 999}, "steps"),
    ({"kind": "text2world", "prompt": "x", "steps": True}, "steps"),
    ({"kind": "text2world", "prompt": "x", "rm": "-rf"}, "unknown"),
    ({"kind": "text2world", "prompt": "x" * 3000}, "prompt"),
    ({"kind": "image2world", "image": {"filename": "a.exe", "data_base64": "AAAA"}}, "file type"),
    ({"kind": "image2world", "image": {"filename": "a.png", "data_base64": "not base64!"}}, "base64"),
    ({"kind": "image2world"}, "image"),
    ({"kind": "text2world", "prompt": "x", "dry_run": "yes"}, "dry_run"),
])
def test_validate_rejects(body, msg):
    with pytest.raises(ValidationError, match=msg):
        validate_request(body)


def test_upload_name_is_sanitized_and_size_limited():
    data = base64.b64encode(b"\x89PNG....").decode()
    _, params, uploads = validate_request({"kind": "image2world",
                                           "image": {"filename": "../../etc/pa ss.PNG", "data_base64": data}})
    assert params["input"] == "pa_ss.png" and list(uploads) == ["pa_ss.png"]
    with pytest.raises(ValidationError, match="limit"):
        validate_request({"kind": "image2world", "image": {"filename": "a.png", "data_base64": data}}, max_upload_bytes=3)


def test_build_command(tmp_path):
    cmd = build_command("video2world", {"input": "clip.mp4", "frames": 30, "no_prep": True, "greedy": True,
                                        "dry_run": True, "seed": 3}, tmp_path, config="c.yaml", python="py")
    assert cmd[:5] == ["py", "-m", "orbis", "--config", "c.yaml"]
    assert cmd[5:7] == ["video2world", str(tmp_path / "input" / "clip.mp4")]
    assert "--no-prep" in cmd and "--dry-run" in cmd and "--greedy" not in cmd
    assert cmd[cmd.index("--out") + 1] == str(tmp_path / "world") and cmd[cmd.index("--frames") + 1] == "30"
    # a prompt that looks like a flag is one argv item, never parsed by a shell
    cmd = build_command("text2world", {"prompt": "--help; rm -rf /"}, tmp_path, python="py")
    assert cmd[4] == "--help; rm -rf /"


# ---- store ----------------------------------------------------------------------------------
def test_store_lifecycle_and_recovery(tmp_path):
    s = JobStore(tmp_path / "j.db")
    a = s.create("text2world", {"prompt": "a"})
    b = s.create("text2world", {"prompt": "b"})
    p = s.create("image2world", {"input": "x.png"}, status="preparing")
    assert s.claim_next()["id"] == a["id"]
    assert s.request_cancel(b["id"])["status"] == "cancelled"
    assert s.claim_next() is None  # the preparing job is not claimable yet
    assert s.request_cancel(a["id"])["cancel_requested"] is True
    s.close()
    s = JobStore(tmp_path / "j.db")
    assert s.recover() == 2
    assert s.get(a["id"])["status"] == "interrupted" and s.get(p["id"])["status"] == "failed"
    assert s.counts() == {"interrupted": 1, "cancelled": 1, "failed": 1}


# ---- worker -----------------------------------------------------------------------------------
@pytest.mark.parametrize("prompt,status,gate", [("ok", "done", True), ("gatefail", "done", False),
                                                 ("error", "failed", None)])
def test_worker_runs_job(tmp_path, prompt, status, gate):
    s = JobStore(tmp_path / "j.db")
    w = Worker(s, tmp_path / "jobs", command=fake_command(tmp_path), poll=0.05)
    job = s.create("text2world", {"prompt": prompt})
    w.prepare(job, {})
    assert w.run_job(s.claim_next()) == status
    j = s.get(job["id"])
    assert j["status"] == status and j["result"]["gate_pass"] == gate
    if status == "failed":
        assert "boom" in j["error"] and j["exit_code"] == 1
    else:
        assert j["result"]["export_files"] == ["world.glb"]
    assert "fake engine starting" in (tmp_path / "jobs" / job["id"] / "log.txt").read_text()


def test_worker_cancel_and_timeout(tmp_path):
    s = JobStore(tmp_path / "j.db")
    w = Worker(s, tmp_path / "jobs", command=fake_command(tmp_path), poll=0.05)
    w.start()
    try:
        job = s.create("text2world", {"prompt": "sleep"})
        wait_for(s, job["id"], ("running",))
        time.sleep(0.3)
        s.request_cancel(job["id"])
        j = wait_for(s, job["id"], timeout=15)
        assert j["status"] == "cancelled"
    finally:
        w.stop()
    w2 = Worker(s, tmp_path / "jobs2", command=fake_command(tmp_path), poll=0.05, timeout_s=0.5)
    job = s.create("text2world", {"prompt": "sleep"})
    assert w2.run_job(s.claim_next()) == "failed"
    assert "time limit" in s.get(job["id"])["error"]


# ---- HTTP API -----------------------------------------------------------------------------------
@pytest.fixture
def api(tmp_path):
    s = JobStore(tmp_path / "j.db")
    w = Worker(s, tmp_path / "jobs", command=fake_command(tmp_path), poll=0.05)
    svc = OrbisService(s, w, token="sekret")
    srv, _ = svc.serve_in_thread(port=0)
    w.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"

    def call(method, path, body=None, token="sekret"):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(base + path, data=data, method=method)
        if token:
            req.add_header("Authorization", f"Bearer {token}")
        if data:
            req.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                raw = r.read()
                return r.status, (json.loads(raw) if r.headers.get_content_type() == "application/json" else raw)
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read() or b"{}")
    yield call, s
    srv.shutdown()
    w.stop()
    s.close()


def test_api_end_to_end(api):
    call, store = api
    assert call("GET", "/health", token=None)[0] == 200
    assert call("GET", "/jobs", token=None)[0] == 401
    assert call("GET", "/jobs", token="wrong")[0] == 401
    code, job = call("POST", "/jobs", {"kind": "text2world", "prompt": "ok"})
    assert code == 202 and job["status"] in ("queued", "running")
    wait_for(store, job["id"])
    code, j = call("GET", f"/jobs/{job['id']}")
    assert j["status"] == "done" and j["result"]["gate_pass"] is True
    code, files = call("GET", f"/jobs/{job['id']}/files")
    assert {"path": "export/world.glb", "bytes": 9} in files
    code, data = call("GET", f"/jobs/{job['id']}/files/export/world.glb")
    assert code == 200 and data == b"glTF-fake"
    assert call("GET", f"/jobs/{job['id']}/files/../../j.db")[0] in (400, 404)
    assert call("GET", f"/jobs/{job['id']}/files/%2e%2e/%2e%2e/j.db")[0] in (400, 404)
    code, log = call("GET", f"/jobs/{job['id']}/log")
    assert b"fake engine starting" in log
    assert call("GET", f"/jobs/{job['id']}/report")[1]["status"] == "ok"
    assert call("POST", f"/jobs/{job['id']}/cancel")[0] == 409
    assert call("POST", "/jobs", {"kind": "text2world"})[0] == 400
    assert len(call("GET", "/jobs?status=done")[1]) == 1
    assert call("DELETE", f"/jobs/{job['id']}")[0] == 200
    assert call("GET", f"/jobs/{job['id']}")[0] == 404


def test_api_image_upload_reaches_the_job_folder(api, tmp_path):
    call, store = api
    png = b"\x89PNG\r\n\x1a\nfake"
    code, job = call("POST", "/jobs", {"kind": "image2world", "prompt": "a hall",
                                       "image": {"filename": "hall.png", "data_base64": base64.b64encode(png).decode()}})
    assert code == 202
    wait_for(store, job["id"])
    assert (tmp_path / "jobs" / job["id"] / "input" / "hall.png").read_bytes() == png
    req = json.loads((tmp_path / "jobs" / job["id"] / "request.json").read_text())
    assert req["params"] == {"prompt": "a hall", "input": "hall.png"}


def test_postprocess_adds_lighting_navigation_and_bundle(tmp_path):
    """A finished job that has a panorama, GLB and saved world gets lighting, a navgrid and a bundle."""
    from PIL import Image

    from orbis.jobservice.worker import postprocess_job
    from test_lighting import pano_from_radiance, sunny, tiny_glb
    from test_navigation import room

    out = tmp_path / "world"
    (out / "export").mkdir(parents=True)
    (out / "world").mkdir()
    Image.fromarray(pano_from_radiance(sunny((0.2, 0.9, 0.3)))).save(out / "export" / "panorama.png")
    tiny_glb(out / "export" / "world.glb")
    v, f = room()
    np.savez(out / "world" / "mesh.npz", verts=v.astype(np.float32), faces=f)
    (out / "world" / "world.json").write_text(json.dumps({"meta": {"prompt": "room"}, "views": []}))
    rep = postprocess_job(out)
    assert rep["lighting"]["key_kind"] == "sun" and (out / "export" / "world_lit.glb").is_file()
    assert rep["navigation"]["main_region_area_m2"] > 10 and (out / "export" / "navgrid.json").is_file()
    assert rep["bundle"]["files"] >= 5 and (out / "world.orbisworld").is_file()
    # nothing there: every step is skipped, none raises
    assert all("skipped" in v for v in postprocess_job(tmp_path / "empty").values())
