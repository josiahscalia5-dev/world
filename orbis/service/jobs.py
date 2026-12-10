"""Request validation and the command line each job runs."""

from __future__ import annotations

import base64
import binascii
import re
import sys
from pathlib import Path

KINDS = ("text2world", "image2world", "video2world")
IMAGE_EXT = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
VIDEO_EXT = (".mp4", ".mov", ".mkv", ".webm", ".avi")
MAX_PROMPT = 2000
MAX_STEPS = 64
MAX_FRAMES = 400
_BOOL_FLAGS = ("no_eval", "no_export", "greedy", "no_prep", "dry_run")


class ValidationError(ValueError):
    pass


def _int(body: dict, key: str, lo: int, hi: int, default=None):
    v = body.get(key, default)
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, int):
        raise ValidationError(f"'{key}' must be an integer")
    if not lo <= v <= hi:
        raise ValidationError(f"'{key}' must be between {lo} and {hi}")
    return v


def _safe_name(name: str, allowed: tuple[str, ...]) -> str:
    base = Path(str(name)).name
    stem, ext = Path(base).stem, Path(base).suffix.lower()
    if ext not in allowed:
        raise ValidationError(f"file type '{ext or '(none)'}' is not accepted; use one of {', '.join(allowed)}")
    stem = re.sub(r"[^A-Za-z0-9_.-]", "_", stem)[:64] or "input"
    return stem + ext


def _decode_upload(body: dict, key: str, allowed: tuple[str, ...], max_bytes: int) -> tuple[str, bytes]:
    up = body.get(key)
    if not isinstance(up, dict) or "data_base64" not in up:
        raise ValidationError(f"'{key}' must be an object with 'filename' and 'data_base64'")
    name = _safe_name(up.get("filename", "input" + allowed[0]), allowed)
    try:
        data = base64.b64decode(up["data_base64"], validate=True)
    except (binascii.Error, TypeError, ValueError):
        raise ValidationError(f"'{key}.data_base64' is not valid base64") from None
    if not data:
        raise ValidationError(f"'{key}' is empty")
    if len(data) > max_bytes:
        raise ValidationError(f"'{key}' is {len(data)} bytes; the limit is {max_bytes}")
    return name, data


def validate_request(body: dict, max_upload_bytes: int = 200 * 1024 * 1024) -> tuple[str, dict, dict[str, bytes]]:
    """Checks a job request. Returns (kind, params, uploads) where uploads maps a safe file name to its bytes.

    params holds only plain JSON values and is what the store keeps; uploaded bytes are written to the job's
    folder by the worker, never kept in the database.
    """
    if not isinstance(body, dict):
        raise ValidationError("the request body must be a JSON object")
    kind = body.get("kind")
    if kind not in KINDS:
        raise ValidationError(f"'kind' must be one of {', '.join(KINDS)}")
    params: dict = {}
    uploads: dict[str, bytes] = {}
    prompt = body.get("prompt", "")
    if not isinstance(prompt, str) or len(prompt) > MAX_PROMPT:
        raise ValidationError(f"'prompt' must be text of at most {MAX_PROMPT} characters")
    prompt = prompt.strip()
    if kind == "text2world" and not prompt:
        raise ValidationError("text2world needs a 'prompt'")
    if prompt:
        params["prompt"] = prompt
    if kind == "image2world":
        name, data = _decode_upload(body, "image", IMAGE_EXT, max_upload_bytes)
        params["input"] = name
        uploads[name] = data
    if kind == "video2world":
        name, data = _decode_upload(body, "video", VIDEO_EXT, max_upload_bytes)
        params["input"] = name
        uploads[name] = data
        frames = _int(body, "frames", 2, MAX_FRAMES)
        if frames is not None:
            params["frames"] = frames
    steps = _int(body, "steps", 0, MAX_STEPS)
    if steps is not None:
        params["steps"] = steps
    seed = _int(body, "seed", 0, 2**31 - 1)
    if seed is not None:
        params["seed"] = seed
    for flag in _BOOL_FLAGS:
        v = body.get(flag, False)
        if not isinstance(v, bool):
            raise ValidationError(f"'{flag}' must be true or false")
        if v:
            params[flag] = True
    unknown = set(body) - {"kind", "prompt", "image", "video", "frames", "steps", "seed", *_BOOL_FLAGS}
    if unknown:
        raise ValidationError(f"unknown field(s): {', '.join(sorted(unknown))}")
    return kind, params, uploads


def build_command(kind: str, params: dict, job_dir: Path, config: str | None = None,
                  python: str = sys.executable) -> list[str]:
    """The argv for one job. The world goes to ``<job_dir>/world`` (report.json, world/, export/)."""
    job_dir = Path(job_dir)
    cmd = [python, "-m", "orbis"]
    if config:
        cmd += ["--config", str(config)]
    cmd.append(kind)
    if kind == "text2world":
        cmd.append(params["prompt"])
    else:
        cmd.append(str(job_dir / "input" / params["input"]))
        if kind == "image2world" and params.get("prompt"):
            cmd += ["--prompt", params["prompt"]]
        if kind == "video2world" and "frames" in params:
            cmd += ["--frames", str(params["frames"])]
        if kind == "video2world" and params.get("no_prep"):
            cmd.append("--no-prep")
    cmd += ["--out", str(job_dir / "world")]
    if "steps" in params:
        cmd += ["--steps", str(params["steps"])]
    if "seed" in params:
        cmd += ["--seed", str(params["seed"])]
    for flag in ("no_eval", "no_export", "greedy", "dry_run"):
        if params.get(flag) and not (flag == "greedy" and kind == "video2world"):
            cmd.append("--" + flag.replace("_", "-"))
    return cmd


def summarize_report(report: dict) -> dict:
    """The parts of the engine's report.json that a client needs to see in a job listing."""
    gate = (report.get("qc") or {}).get("gate") or {}
    est = report.get("estimate") or {}
    return {
        "engine_job_id": report.get("job_id"),
        "engine_status": report.get("status"),
        "error": report.get("error"),
        "estimate": est,
        "actual_seconds": report.get("actual_seconds"),
        "spend_usd": report.get("spend_usd"),
        "gate_pass": gate.get("pass") if gate else None,
        "export_files": sorted(((report.get("export") or {}).get("files") or {}).values()),
    }
