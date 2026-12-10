"""The Orbis assistant: turns plain-English requests into real engine jobs.

How it works:
- **Planner.** It reads one message and picks one tool with its arguments. This planner is rule-based. It understands
  the command families listed in ``EXAMPLES`` and says so plainly when it does not understand. It uses no language
  model. A language-model planner (a local model, or a paid API once the owner authorizes it) can replace it behind
  the same ``plan()`` method. The tools, the confirmations and the session memory stay as they are.
- **Tools.** They are the service's own operations: generate from text, an image or a video; expand; edit (remove,
  move, recolor, regenerate); export; render a camera path; evaluate; describe; list worlds; job status; cancel.
  Each one calls the job queue or the world library. Nothing is simulated.
- **Confirmation.** Jobs that run longer than ``confirm_seconds`` show the engine's own time estimate first. They
  start only after "yes" (or ``confirm: true``).
- **Memory.** Each session remembers the last world, job and upload, so "export it" or "remove the lamp" refer to
  them. Sessions are JSON files under ``<home>/assistant/``.

Directions for "move" use the world frame of the first view: right = +x, down = +y, forward = +z (OpenCV axes,
metres).
"""

from __future__ import annotations

import re
import secrets
import time
from dataclasses import dataclass, field
from pathlib import Path

from .schemas import DEFAULT_EXPORT_FORMATS, GENERATION
from .store import Conflict, Invalid, NotFound, read_json, write_json

WORLD_ID_RE = re.compile(r"\bw_[0-9]{8}_[0-9]{6}_[0-9a-f]{6}\b")
JOB_ID_RE = re.compile(r"\bj_[0-9]{8}_[0-9]{6}_[0-9a-f]{6}\b")

EXAMPLES = [
    "create a world of a cozy cabin interior with a fireplace",
    "quick draft: a sunlit greenhouse full of plants",
    "turn this photo into a world   (attach an image upload)",
    "turn this video into a world   (attach a video upload)",
    "open this saved world   (attach a .orbisworld upload)",
    "expand the world by 6 steps",
    "remove the chair",
    "move the sofa left by 0.5 m",
    "make the table red",
    "regenerate the lamp as a tall brass floor lamp",
    "export it as glb and ply",
    "render an orbit video",
    "evaluate the world",
    "describe the world",
    "list my worlds",
    "status",
    "cancel",
]

COLORS = {
    "red": (1.0, 0.15, 0.15), "green": (0.2, 0.8, 0.25), "blue": (0.2, 0.35, 1.0), "yellow": (1.0, 0.9, 0.2),
    "orange": (1.0, 0.55, 0.1), "purple": (0.6, 0.25, 0.9), "violet": (0.6, 0.25, 0.9), "pink": (1.0, 0.45, 0.75),
    "white": (1.0, 1.0, 1.0), "black": (0.06, 0.06, 0.06), "gray": (0.5, 0.5, 0.5), "grey": (0.5, 0.5, 0.5),
    "brown": (0.55, 0.35, 0.2), "gold": (1.0, 0.8, 0.3), "golden": (1.0, 0.8, 0.3), "teal": (0.1, 0.7, 0.7),
    "cyan": (0.2, 0.9, 0.95), "silver": (0.75, 0.75, 0.78), "beige": (0.9, 0.82, 0.65),
}
COLOR_RE = "|".join(sorted(COLORS, key=len, reverse=True))
DIRECTIONS = {
    "left": (-1, 0, 0), "right": (1, 0, 0), "up": (0, -1, 0), "upward": (0, -1, 0), "upwards": (0, -1, 0),
    "down": (0, 1, 0), "downward": (0, 1, 0), "downwards": (0, 1, 0), "forward": (0, 0, 1), "forwards": (0, 0, 1),
    "away": (0, 0, 1), "back": (0, 0, -1), "backward": (0, 0, -1), "backwards": (0, 0, -1), "closer": (0, 0, -1),
}
DIR_RE = "|".join(sorted(DIRECTIONS, key=len, reverse=True))
FORMAT_WORDS = {
    "glb": ("glb",), "gltf": ("glb",), "mesh": ("glb",), "ply": ("ply",), "splat": ("splat",), "splats": ("splat",),
    "gaussian": ("ply", "splat"), "gaussians": ("ply", "splat"), "godot": ("glb", "godot"), "panorama": ("panorama",),
    "360": ("panorama",), "equirect": ("panorama",), "equirectangular": ("panorama",), "web": ("web", "viewer"),
    "viewer": ("web", "viewer"), "browser": ("web", "viewer"), "camera": ("camera",), "cameras": ("camera",),
}
YES = re.compile(r"^(yes|yep|yeah|y|ok|okay|sure|confirm|confirmed|go|go ahead|do it|start|start it|please do|run it)[.! ]*$")
NO = re.compile(r"^(no|nope|n|don'?t|stop|cancel|cancel that|never ?mind|forget it)[.! ]*$")
WORLD_TAIL = re.compile(r"\s+(?:from|in|of|on|inside)\s+(?:the\s+|this\s+|that\s+|my\s+)?(?:(?:last|current)\s+)?"
                        r"(?:world|scene)?\s*(?:w_\S+)?\s*$")
STOP = {"the", "a", "an", "my", "this", "that", "world", "scene", "please", "it", "of", "in", "with", "and"}


@dataclass
class Plan:
    tool: str
    args: dict = field(default_factory=dict)
    needs_world: bool = False


class Assistant:
    def __init__(self, queue, store, uploads, home, confirm_seconds: float = 120.0):
        self.queue, self.store, self.uploads = queue, store, uploads
        self.root = Path(home) / "assistant"
        self.root.mkdir(parents=True, exist_ok=True)
        self.confirm_seconds = confirm_seconds

    # ---- sessions -----------------------------------------------------------------------
    def _session_path(self, sid: str) -> Path:
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", sid):
            raise Invalid("session_id may use letters, digits, '_' and '-' (at most 64)")
        return self.root / f"{sid}.json"

    def _load(self, sid: str) -> dict:
        return read_json(self._session_path(sid)) or {"id": sid, "created_at": time.time(), "history": [],
                                                      "last_world_id": None, "last_job_id": None,
                                                      "last_upload_id": None, "pending": None}

    # ---- entry point --------------------------------------------------------------------
    def handle(self, message: str, session_id: str | None = None, upload_id: str | None = None,
               confirm: bool = False) -> dict:
        sid = session_id or f"s_{secrets.token_hex(6)}"
        s = self._load(sid)
        text = " ".join(str(message).strip().split())
        if upload_id:
            self.uploads.get(upload_id)
            s["last_upload_id"] = upload_id
        s["history"].append({"role": "user", "text": text[:2000], "t": time.time()})
        from pydantic import ValidationError

        from ..budget import ComputeBudgetExceeded, SpendingBlocked
        try:
            out = self._dispatch(text, s, upload_id, confirm)
        except (NotFound, Invalid, Conflict) as ex:
            out = _reply(f"I couldn't do that: {_msg(ex)}")
        except ValidationError as ex:
            first = ex.errors()[0] if ex.errors() else {"msg": str(ex)}
            where = ".".join(str(x) for x in first.get("loc", ()) if x not in ("text2world", "image2world"))
            out = _reply(f"I couldn't do that: {first['msg']}{f' ({where})' if where else ''}.")
        except (ComputeBudgetExceeded, SpendingBlocked) as ex:
            out = _reply(f"That job is over the engine's limits, so I didn't start it: {ex}. Try fewer steps or "
                         "frames, or raise budget.max_compute_minutes_per_job in the config.")
        s["history"].append({"role": "assistant", "text": out["reply"][:2000], "t": time.time()})
        s["history"] = s["history"][-60:]
        write_json(self._session_path(sid), s)
        out["session_id"] = sid
        out["context"] = {k: s.get(k) for k in ("last_world_id", "last_job_id", "last_upload_id")}
        out["pending"] = s.get("pending")
        out["planner"] = "rules"
        return out

    # ---- planning -----------------------------------------------------------------------
    def plan(self, text: str, upload_media: str | None = None) -> Plan | None:
        """One message -> one tool call, or None when the message is not understood."""
        low = text.lower().strip().rstrip(".!?")
        low = re.sub(r"^(?:hey |hi |hello )?(?:orbis[,:]?\s+)?(?:please\s+|can you\s+|could you\s+|would you\s+|"
                     r"i want you to\s+|i'd like you to\s+|i want to\s+|let's\s+)*", "", low)
        if re.fullmatch(r"(help|what can you do|commands|how do i use (this|you)|\?)", low):
            return Plan("help")
        if re.match(r"(cancel|abort|stop)\b", low) and not re.search(r"\b(world|scene)\b", low):
            return Plan("cancel", {"job_id": _first(JOB_ID_RE, low)})
        if re.search(r"\b(status|progress)\b", low) or re.search(
                r"\b(is it|is the (job|world)|are you) (done|ready|finished)\b|\bhow('s| is) (it|the job) going\b", low):
            return Plan("status", {"job_id": _first(JOB_ID_RE, low)})
        if re.search(r"\b(list|show|what are|which)\b.*\bworlds\b|\bmy worlds\b|\bwhat worlds\b", low):
            return Plan("list")
        if re.match(r"(delete|remove|erase|trash)\s+(?:the\s+|this\s+|that\s+|my\s+)?(world|scene)\b", low):
            return Plan("refuse_delete", needs_world=False)
        if re.search(r"\b(describe|tell me about|details (of|about|for)|info(rmation)? (on|about))\b", low) or \
                re.fullmatch(r"what('s| is) in (it|the world|this world)", low):
            return Plan("describe", needs_world=True)
        if re.search(r"\bexport\b|\bdownload\b|\bsave (it )?as\b", low):
            fmts = []
            for w in re.findall(r"[a-z0-9]+", low):
                fmts += [f for f in FORMAT_WORDS.get(w, ()) if f not in fmts]
            if re.search(r"\b(all|everything|every format)\b", low) or not fmts:
                fmts = list(DEFAULT_EXPORT_FORMATS)
            return Plan("export", {"formats": fmts}, needs_world=True)
        m = re.search(r"\b(render|make|create|record|show|give me)\b.*\b(tour|video|orbit|fly[- ]?through|walk[- ]?through"
                      r"|look[- ]?around|dolly|turntable)\b", low)
        if m:
            path = "orbit" if re.search(r"\b(orbit|turntable)\b", low) else \
                "dolly" if re.search(r"\b(dolly|fly[- ]?through|walk[- ]?through|push[- ]?in)\b", low) else "look-around"
            sec = re.search(r"(\d+(?:\.\d+)?)\s*(?:s|sec|secs|seconds?)\b", low)
            frames = int(round(float(sec.group(1)) * 24)) if sec else 72
            return Plan("render_path", {"path": path, "frames": max(2, min(1440, frames))}, needs_world=True)
        if re.search(r"\b(evaluate|assess|rate|score|quality check|check (the )?quality)\b", low):
            return Plan("evaluate", needs_world=True)
        m = re.search(r"\b(expand|extend|grow|complete|fill in|explore more of)\b", low)
        if m and not re.match(r"(create|generate|make|build)\b", low):
            st = re.search(r"(\d+)\s*(?:more\s+)?(?:steps?|views?|times?)?", low[m.end():])
            return Plan("expand", {"steps": max(1, min(80, int(st.group(1)))) if st else 4}, needs_world=True)
        edit = _parse_edit(low)
        if edit:
            return edit
        wants_world = re.search(r"\b(world|scene|environment|space|level|room|place|map|3d)\b", low)
        if upload_media and (re.search(r"\b(this|the|my|that)\s+(photo|image|picture|pic|video|clip|footage|"
                                       r"upload|file)\b", low) or wants_world):
            kind = "image2world" if upload_media == "image" else "video2world"
            hint = re.sub(r"^.*?\b(?:into|to)\s+(?:an?\s+)?(?:3d\s+)?(?:world|scene)\b[,:]?\s*", "", low)
            hint = "" if hint == low else hint
            return Plan(kind, {"prompt": hint.strip()})
        m = re.match(r"(?:(?:quick|fast)\s+(?:draft|preview)|draft|preview)\s*[:,-]?\s*(?P<p>.+)", low)
        if m and len(m.group("p")) >= 3:
            return Plan("text2world", {"prompt": _clean_prompt(m.group("p")), "steps": 0})
        m = re.match(r"(?:text to world|text2world)\s*[:,-]\s*(?P<p>.+)", low)
        if m:
            return Plan("text2world", {"prompt": _clean_prompt(m.group("p")), **_steps(low)})
        m = re.match(r"(?:create|generate|make|build|design|imagine|construct|give me|show me|i want|i need)\s+"
                     r"(?:me\s+)?(?:an?\s+|the\s+|some\s+)?(?:new\s+)?(?:3d\s+)?(?:world|scene|environment|space|level|"
                     r"place|map)?\s*(?:of|with|showing|featuring|that looks like|that is|where|like|called|:|-)?\s*"
                     r"(?P<p>.+)", low)
        if m and len(_clean_prompt(m.group("p"))) >= 3:
            return Plan("text2world", {"prompt": _clean_prompt(m.group("p")), **_steps(low)})
        return None

    # ---- execution ----------------------------------------------------------------------
    def _dispatch(self, text: str, s: dict, upload_id: str | None, confirm: bool) -> dict:
        low = text.lower().strip()
        pending = s.get("pending")
        if pending and (confirm or YES.match(low)):
            s["pending"] = None
            return self._start(pending["request"], s, confirmed=True)
        if pending and NO.match(low):
            s["pending"] = None
            return _reply("Okay, I won't start it.")
        if confirm and not pending:
            return _reply("There is nothing waiting for confirmation.")
        media = None
        up = upload_id or None
        if up:
            media = self.uploads.get(up)["media"]
        if media == "bundle":  # a saved world: restore it into the library (checksums verified first)
            rec = self.store.import_bundle(self.uploads.path(up), None)
            s["last_world_id"] = rec["id"]
            return _reply(f"Restored the saved world as {rec['id']} ({rec['title']}).",
                          actions=[_act("import_bundle", {"upload_id": up}, rec)], world_id=rec["id"])
        plan = self.plan(text, media)
        if plan is None and s.get("last_upload_id") and not up and re.search(
                r"\b(this|the|that|my)\s+(photo|image|picture|video|clip|upload)\b", low):
            up = s["last_upload_id"]
            plan = self.plan(text, self.uploads.get(up)["media"])
        if plan is None:
            return _reply("I didn't understand that. I can run these kinds of requests: " + "; ".join(EXAMPLES[:12]) +
                          ". Say 'help' for the full list.", understood=False)
        if plan.tool == "help":
            return _reply("I run the Orbis engine for you. Things you can ask:\n- " + "\n- ".join(EXAMPLES) +
                          "\nLong jobs show a time estimate first and start after you say yes. "
                          "I understand these command families; I'm not a general chatbot yet.")
        if plan.tool == "refuse_delete":
            return _reply("I don't delete worlds from chat. Deleting moves a world to the trash; do it from the "
                          "world library (DELETE /api/v1/worlds/<id>).")
        if plan.tool == "list":
            return self._list()
        if plan.tool == "status":
            return self._status(plan.args.get("job_id") or s.get("last_job_id"), s)
        if plan.tool == "cancel":
            jid = plan.args.get("job_id") or s.get("last_job_id")
            if not jid:
                return _reply("There's no job to cancel in this conversation.")
            job = self.queue.cancel(jid)
            return _reply(f"Job {jid} is now {job['status']}.", actions=[_act("cancel_job", {"job_id": jid}, job)],
                          job_id=jid)
        if plan.tool in ("image2world", "video2world"):
            req = {"type": plan.tool, "upload_id": up, **{k: v for k, v in plan.args.items() if v}}
            return self._start(req, s)
        if plan.tool == "text2world":
            req = {"type": "text2world", **plan.args}
            return self._start(req, s)
        world_id, problem = self._resolve_world(text, s)
        if problem:
            return problem
        s["last_world_id"] = world_id
        if plan.tool == "describe":
            return self._describe(world_id)
        req = {"world_id": world_id, **plan.args}
        if plan.tool == "edit":
            req["type"] = "edit"
        else:
            req["type"] = plan.tool
        return self._start(req, s)

    def _start(self, req: dict, s: dict, confirmed: bool = False) -> dict:
        kind = req["type"]
        est = None
        if kind in GENERATION and self.queue.estimator is not None:
            from .schemas import parse_job
            est = self.queue.estimator(parse_job(req).model_dump())
        slow = (est is not None and est.get("total_seconds", 0) > self.confirm_seconds) or \
            (kind == "edit" and req.get("op") == "regenerate")
        if slow and not confirmed:
            s["pending"] = {"request": req, "estimate": est, "created_at": time.time()}
            if est:
                why = f"The engine estimates about {_dur(est['total_seconds'])} on this machine"
            else:
                why = "Regenerating loads the inpainting model and takes several minutes on a CPU"
            return _reply(f"{why} for {_describe_request(req)}. Say 'yes' to start it, or 'no' to drop it.",
                          requires_confirmation=True, estimate=est)
        job = self.queue.submit(req)
        s["last_job_id"] = job["id"]
        if job.get("world_id"):
            s["last_world_id"] = job["world_id"]
        eta = job.get("estimate") or est
        tail = f" Estimated {_dur(eta['total_seconds'])} on this machine." if eta else ""
        return _reply(f"Started: {_describe_request(req)} (job {job['id']}).{tail} Ask 'status' any time.",
                      actions=[_act(kind, req, job)], job_id=job["id"], world_id=job.get("world_id"), estimate=eta)

    def _resolve_world(self, text: str, s: dict) -> tuple[str | None, dict | None]:
        m = WORLD_ID_RE.search(text)
        if m:
            rec = self.store.record(m.group(0))
            if rec.get("status") != "ready":
                return None, _reply(f"World {rec['id']} is {rec['status']}, not ready yet.")
            return rec["id"], None
        ready = [r for r in self.store.list() if r.get("status") == "ready"]
        name = re.search(r"\b(?:the|my)\s+([\w\s'-]{3,40}?)\s+(?:world|scene)\b|\b(?:world|scene)\s+(?:called|named|"
                         r"titled)\s+['\"]?([\w\s'-]{3,40})", text.lower())
        if name:
            words = {w for w in re.findall(r"[a-z0-9']+", (name.group(1) or name.group(2) or "")) if w not in STOP}
            scored = sorted(((len(words & set(re.findall(r"[a-z0-9']+", r.get("title", "").lower()))), r) for r in ready),
                            key=lambda x: -x[0])
            if words and scored and scored[0][0] > 0 and (len(scored) == 1 or scored[0][0] > scored[1][0]):
                return scored[0][1]["id"], None
        last = s.get("last_world_id")
        if last:
            try:
                if self.store.record(last).get("status") == "ready":
                    return last, None
            except NotFound:
                pass
        if len(ready) == 1:
            return ready[0]["id"], None
        if not ready:
            return None, _reply("There are no finished worlds yet. Create one first, for example: "
                                "'create a world of a cozy cabin interior'.")
        names = "; ".join(f"{r['id']} ({r['title']})" for r in ready[:5])
        return None, _reply(f"Which world? Mention its id. Recent worlds: {names}.")

    def _list(self) -> dict:
        recs = self.store.list()
        if not recs:
            return _reply("You have no worlds yet.", actions=[_act("list_worlds", {}, [])])
        lines = [f"{r['id']}: {r['title']} [{r['status']}]" for r in recs[:10]]
        more = f" (and {len(recs) - 10} more)" if len(recs) > 10 else ""
        return _reply(f"Your worlds{more}:\n- " + "\n- ".join(lines),
                      actions=[_act("list_worlds", {}, [{k: r.get(k) for k in ("id", "title", "status")} for r in recs])])

    def _describe(self, world_id: str) -> dict:
        w = self.store.summary(world_id)
        st = w.get("stats") or {}
        gate = w.get("quality_gate")
        parts = [f"{w['title']} ({w['id']}) is a {w['kind']} world, {w['status']}."]
        if st:
            parts.append(f"It has {st.get('gaussians', 0):,} Gaussian splats, {st.get('mesh_faces', 0):,} mesh faces "
                         f"and {st.get('views', 0)} views.")
        if gate is not None:
            parts.append(f"Quality gate: {'passed' if gate.get('pass') else 'failed'}.")
        if w.get("parent_id"):
            parts.append(f"It was made from {w['parent_id']}.")
        if w.get("viewers"):
            parts.append("Viewers: " + ", ".join(w["viewers"]) + ".")
        return _reply(" ".join(parts), actions=[_act("describe_world", {"world_id": world_id}, w)], world_id=world_id)

    def _status(self, job_id: str | None, s: dict) -> dict:
        if not job_id:
            return _reply("There's no job in this conversation yet.")
        job = self.queue.get(job_id)
        p = job.get("progress") or {}
        st = job["status"]
        if st == "queued":
            ahead = len([j for j in self.queue.list("queued") if j["created_at"] < job["created_at"]])
            msg = f"Job {job_id} is waiting; {ahead} job(s) ahead of it."
        elif st == "running":
            stage = p.get("stage") or "starting"
            msg = f"Job {job_id} is running ({stage}), {_dur(p.get('elapsed_seconds') or 0)} so far"
            msg += f" of about {_dur(p['estimated_seconds'])}." if p.get("estimated_seconds") else "."
        elif st == "succeeded":
            msg = f"Job {job_id} finished."
            if job.get("world_id"):
                s["last_world_id"] = job["world_id"]
                w = self.store.summary(job["world_id"])
                if w.get("viewers"):
                    msg += " Open it in the viewer: " + ", ".join(w["viewers"].values()) + "."
                gate = w.get("quality_gate")
                if gate is not None:
                    msg += f" Quality gate: {'passed' if gate.get('pass') else 'failed'}."
        elif st == "failed":
            msg = f"Job {job_id} failed: {job.get('error')}"
        else:
            msg = f"Job {job_id} was cancelled."
        return _reply(msg, actions=[_act("job_status", {"job_id": job_id}, job)], job_id=job_id,
                      world_id=job.get("world_id"))


# ---- parsing helpers --------------------------------------------------------------------------
def _parse_edit(low: str) -> Plan | None:
    m = re.match(r"(?:regenerate|replace|redo|redraw)\s+(?:the\s+|that\s+|this\s+)?(?P<obj>.+?)"
                 r"(?:\s+(?:with|as|into|by)\s+(?P<prompt>.+))?$", low)
    if m:
        return _edit("regenerate", m.group("obj"), prompt=(m.group("prompt") or "").strip())
    m = re.match(r"(?:remove|delete|erase|take out|take away|get rid of|clear)\s+(?:all\s+)?(?:the\s+|that\s+|this\s+)?"
                 r"(?P<obj>.+)$", low)
    if m:
        return _edit("remove", m.group("obj"))
    m = re.match(rf"(?:move|shift|push|slide|nudge)\s+(?:the\s+|that\s+|this\s+)?(?P<obj>.+?)\s+(?:to\s+the\s+|"
                 rf"further\s+|a\s+bit\s+|a\s+little\s+)?(?P<dir>{DIR_RE})\b(?:\s+by\s+(?P<amt>\d+(?:\.\d+)?)\s*"
                 rf"(?P<unit>cm|centimet(?:er|re)s?|mm|m|met(?:er|re)s?)?)?", low)
    if m:
        amt = float(m.group("amt")) if m.group("amt") else 0.5
        unit = m.group("unit") or "m"
        amt = amt / 100 if unit.startswith("c") else amt / 1000 if unit == "mm" else amt
        d = DIRECTIONS[m.group("dir")]
        return _edit("move", m.group("obj"), translate=[round(c * amt, 4) for c in d])
    shade = r"(?:(?P<mod>light|pale|dark|deep|bright)\s+)?"
    m = re.match(rf"(?:recolou?r|paint|colou?r|tint)\s+(?:the\s+|that\s+|this\s+)?(?P<obj>.+?)\s+(?:to\s+|in\s+)?"
                 rf"{shade}(?P<c>{COLOR_RE})\b", low) or \
        re.match(rf"(?:make|turn)\s+(?:the|that|this|my)\s+(?P<obj>.+?)\s+(?:to\s+|into\s+)?{shade}(?P<c>{COLOR_RE})\b",
                 low)
    if m:
        rgb = COLORS[m.group("c")]
        if m.group("mod") in ("light", "pale"):
            rgb = tuple(round(0.5 * c + 0.5, 4) for c in rgb)
        elif m.group("mod") in ("dark", "deep"):
            rgb = tuple(round(0.55 * c, 4) for c in rgb)
        return _edit("recolor", m.group("obj"), rgb=list(rgb))
    return None


def _edit(op: str, obj: str, **kw) -> Plan | None:
    obj = WORLD_TAIL.sub("", obj).strip(" ,.'\"")
    obj = re.sub(r"^(?:the|that|this|a|an)\s+", "", obj)
    if not obj or obj in ("it", "world", "scene") or len(obj) > 200:
        return None
    return Plan("edit", {"op": op, "select": obj, **{k: v for k, v in kw.items() if v not in (None, "")}},
                needs_world=True)


def _clean_prompt(p: str) -> str:
    p = re.sub(r"\s+with\s+\d+\s+(?:expansion\s+)?steps?\b", "", p)
    return p.strip(" ,.:;-'\"")


def _steps(low: str) -> dict:
    m = re.search(r"\b(\d+)\s+(?:expansion\s+)?steps?\b", low)
    if m:
        return {"steps": max(0, min(80, int(m.group(1))))}
    if re.search(r"\b(quick|fast|draft|preview|rough)\b", low):
        return {"steps": 0}
    return {}


def _first(rx: re.Pattern, text: str) -> str | None:
    m = rx.search(text)
    return m.group(0) if m else None


def _dur(seconds: float) -> str:
    seconds = float(seconds or 0)
    if seconds < 90:
        return f"{seconds:.0f} s"
    if seconds < 5400:
        return f"{seconds / 60:.0f} min"
    return f"{seconds / 3600:.1f} h"


def _describe_request(req: dict) -> str:
    k = req["type"]
    if k == "text2world":
        steps = req.get("steps")
        extra = " (keyframe only, no expansion)" if steps == 0 else f" with {steps} expansion steps" if steps else ""
        return f"a world from the text \"{req['prompt']}\"{extra}"
    if k in ("image2world", "video2world"):
        return f"a world from your {'image' if k == 'image2world' else 'video'} {req.get('upload_id')}"
    if k == "expand":
        return f"expanding {req['world_id']} by {req['steps']} steps"
    if k == "edit":
        what = req.get("select") or "the selection"
        detail = {"move": f" by {req.get('translate')}", "recolor": f" to {req.get('rgb')}",
                  "regenerate": f" as \"{req.get('prompt')}\"" if req.get("prompt") else ""}.get(req["op"], "")
        return f"{req['op']} '{what}'{detail} in {req['world_id']} (as a new world; the original stays)"
    if k == "export":
        return f"exporting {req['world_id']} as {', '.join(req.get('formats') or DEFAULT_EXPORT_FORMATS)}"
    if k == "render_path":
        return f"rendering a {req.get('path', 'look-around')} video of {req['world_id']}"
    if k == "evaluate":
        return f"evaluating {req['world_id']}"
    return k


def _act(tool: str, args: dict, result) -> dict:
    return {"tool": tool, "args": args, "result": result}


def _reply(text: str, actions=None, **extra) -> dict:
    out = {"reply": text, "actions": actions or [], "understood": True, "requires_confirmation": False}
    out.update({k: v for k, v in extra.items() if v is not None})
    return out


def _msg(ex: Exception) -> str:
    if isinstance(ex, NotFound):
        return f"I can't find {ex.args[0] if ex.args else 'that'}"
    return str(ex)
