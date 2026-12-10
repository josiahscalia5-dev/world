# Orbis engine service: API v1

The engine service puts the Orbis engine behind a local HTTP API. A website or app (for example the Emergent.sh
homepage and workspace) can then create, explore, edit and export worlds without knowing anything about the engine
inside. It adds no visual design of its own. It is the layer the user interface plugs into.

It wraps the same engine the command line uses (`orbis/orchestrator.py`, `orbis/pipelines/`). The worlds, reports,
licenses and quality gates are the same.

## Run it

```bash
python -m orbis serve                       # http://127.0.0.1:8787/api/v1, data in .orbis/service
python -m orbis serve --port 8787 --home D:/orbis-data --cors-origin https://my-app.example --token "$ORBIS_API_TOKEN"
```

| Option | Default | Meaning |
|---|---|---|
| `--host` | `127.0.0.1` | Only this computer can connect. Use `0.0.0.0` only with a token. |
| `--port` | `8787` | The design preview uses 8765, so the two do not collide. |
| `--home` | `$ORBIS_HOME` or `.orbis/service` | Where worlds, uploads, jobs and assistant sessions are stored. |
| `--cors-origin` | none | Also allow browser calls from this origin (repeatable; `*` allows any). `http://localhost:*` and `http://127.0.0.1:*` are always allowed. |
| `--token` | `$ORBIS_API_TOKEN` | Require `Authorization: Bearer <token>` on every route except `/health` and `/openapi.json`. |
| `--workers` | `1` | Jobs that run at the same time. Engine jobs are CPU- and memory-heavy, so keep 1 on a laptop. |
| `--max-upload-mb` | `512` | Upload size limit. |
| `--config` | built-in defaults | The engine's YAML config (licenses, budget, settings, gates), as for every other command. |

A machine-readable description (OpenAPI 3.1) is served at `GET /api/v1/openapi.json`.

## How it works

1. **Uploads.** Send an image or a video as the raw request body. You get back an `upload_id`.
2. **Jobs.** `POST /api/v1/jobs` with a typed request. You get back a job record at once (`202`). Jobs run one at a
   time, oldest first, each in its own worker process.
   - A crash or an out-of-memory error in a job cannot take the API down.
   - Cancelling stops the process and everything it started.
   - All model memory is returned to the system when the job ends.
3. **Worlds.** Generation, expansion and edit jobs create a new world in the library. Worlds are copy-on-write: an
   edit or an expansion makes a new world that names its parent (`parent_id`), and the parent stays unchanged.
   Export, evaluate and render jobs add files to an existing world.
4. **Persistence.** Everything is a file under `--home`, so the library survives restarts. If the service stops
   while a job runs, the job is marked `failed` ("interrupted") at the next start. Queued jobs stay queued and run.

Job states: `queued` → `running` → `succeeded` | `failed` | `cancelled`.
World states: `pending` (being built) → `ready` | `failed` | `cancelled`. Lists show `ready` and `pending` worlds
unless you ask for `?all=1`.

## Endpoints

All paths start with `/api/v1`. Bodies are JSON unless noted. Errors look like
`{"error": {"code": "...", "message": "...", "details": [...]}}`.

| Method and path | What it does |
|---|---|
| `GET /health` | `{"status": "ok", "version", "uptime_seconds", "jobs": {"queued", "running"}}` |
| `GET /capabilities` | Hardware, the model chosen for each task, which jobs fit in this machine's RAM, export formats, limits, spend policy, the assistant's examples |
| `GET /openapi.json` | OpenAPI 3.1 description |
| `POST /uploads?filename=room.jpg` | Raw file body (not multipart). Images: png, jpg, jpeg, webp, bmp. Videos: mp4, mov, m4v, webm, mkv, avi. Returns `201` with `{id, filename, media, bytes, sha256}` |
| `GET /uploads/{upload_id}` | Upload record |
| `POST /estimate` | Same body as a job. Returns the engine's time and cost estimate and whether it is within the budget, without starting anything |
| `POST /jobs` | Start a job. Returns `202` with the job record |
| `GET /jobs?status=running&limit=50` | Jobs, newest first |
| `GET /jobs/{job_id}` | Job record, with `progress` |
| `GET /jobs/{job_id}/log?offset=0` | Job log from a byte offset. Poll again with `next_offset` |
| `POST /jobs/{job_id}/cancel` | Cancel a queued or running job (`409` if it already ended) |
| `GET /worlds` | The library, newest first; `?all=1` includes failed and cancelled worlds |
| `POST /worlds/import` | `{"path": "...", "title": "..."}`: copy a world made with the command line (a world folder or a job folder) into the library |
| `GET /worlds/{world_id}` | Record, report summary, stats, quality gate, file list with URLs, viewer URLs |
| `PATCH /worlds/{world_id}` | `{"title": "...", "tags": ["..."]}` |
| `DELETE /worlds/{world_id}` | Move the world to `<home>/trash/` (`409` while it is still being built) |
| `GET /worlds/{world_id}/files/{path}` | Download a world file. Supports `Range` and `HEAD` |
| `POST /assistant` | Talk to the Orbis assistant (below) |

## Job types

Every request has a `type`. Unknown fields are rejected.

| `type` | Fields (defaults) | Creates a world? |
|---|---|---|
| `text2world` | `prompt` (3–2000 chars), `steps` (engine default 6), `seed` (0), `complete` (true), `evaluate` (true), `export` (true), `export_formats` (all), `title` | yes |
| `image2world` | `upload_id` (an image), `prompt` (""), `steps` (0 = lift the photo only), `seed`, `complete`, `evaluate`, `export`, `export_formats`, `title` | yes |
| `video2world` | `upload_id` (a video), `frames` (24), `prep` (true), `seed`, `evaluate`, `export`, `export_formats`, `title` | yes |
| `expand` | `world_id`, `steps` (4), `seed`, `complete`, `evaluate`, `export`, `export_formats`, `title` | yes (child world) |
| `edit` | `world_id`, `op` (`remove`, `move`, `recolor`, `regenerate`), `select` (text query) or `box` (`[xmin, ymin, zmin, xmax, ymax, zmax]`), `translate` (`[0,0,0]`), `rgb` (0..1), `prompt` (for regenerate), `seed`, `export`, `export_formats`, `title` | yes (child world) |
| `export` | `world_id`, `formats` (all) | no |
| `evaluate` | `world_id`, `prompt` | no; writes `qc.json` |
| `render_path` | `world_id`, `path` (`look-around`, `orbit`, `dolly`), `frames` (72), `fps` (24), `yaw_span` (90), `distance` (0.5) | no; writes `renders/*.mp4` |

Export formats: `ply` (Gaussian splats), `splat`, `glb` (textured mesh with a collider), `godot` (scene for the
GLB), `camera` (camera path and source cameras), `viewer` (three.js GLB viewer), `panorama` (2560×1280
equirectangular PNG), `web` (the engine's own WebGL2 Gaussian-splat viewer).

The world frame is OpenCV: x right, y down, z forward, in metres, anchored at the first view's camera. Exports
convert to +Y up / -Z forward (see `export/manifest.json`).

Example:

```json
POST /api/v1/jobs
{"type": "image2world", "upload_id": "u_20261210_181500_3fa2c1", "prompt": "a cozy bakery interior", "steps": 0}
```

```json
202
{"id": "j_20261210_181502_9b0d44", "type": "image2world", "status": "queued", "world_id": "w_20261210_181502_77ac10",
 "estimate": {"total_seconds": 61.0, "total_usd_paid_apis": 0.0, "stages": [...]}, "progress": {...}, ...}
```

Progress (`GET /jobs/{id}`):

```json
"progress": {"stage": "geometry:keyframe", "stages_done": ["load:moge2-vits"], "elapsed_seconds": 41.3,
             "estimated_seconds": 61.0, "fraction": 0.677,
             "fraction_basis": "elapsed time against the engine's cost estimate"}
```

`fraction` is elapsed time divided by the engine's estimate, capped at 0.99 until the job ends. It is an estimate,
not a measured percentage. `stage` is the engine stage running now.

## Files and viewers

`GET /worlds/{id}` returns `files_base`, `files[].url` and `viewer_urls`:
- `viewer_urls.splats` is `export/web/index.html`, the engine's WebGL2 Gaussian-splat viewer. It loads
  `world.json` and `world.bin` from its own folder.
- `viewer_urls.mesh` is `export/viewer.html`, the three.js GLB viewer with WASD walking. It loads three.js from a
  CDN.

Embed either one in an iframe:

```html
<iframe src="http://127.0.0.1:8787/api/v1/worlds/w_.../files/export/web/index.html" style="width:100%;height:70vh;border:0"></iframe>
```

With a token, `files_base` is a signed path (`.../files~<signature>/...`). The viewer's own relative requests stay
authorized without a header. Use the URLs the API returns rather than building them.

## The Orbis assistant

```json
POST /api/v1/assistant
{"message": "create a world of a cozy cabin interior with a fireplace", "session_id": "user-42"}
```

```json
{"reply": "The engine estimates about 26 min on this machine for a world from the text \"a cozy cabin interior with a fireplace\". Say 'yes' to start it, or 'no' to drop it.",
 "requires_confirmation": true, "estimate": {...}, "actions": [], "session_id": "user-42",
 "context": {"last_world_id": null, "last_job_id": null, "last_upload_id": null}, "pending": {...},
 "understood": true, "planner": "rules"}
```

Send `{"message": "yes", "session_id": "user-42"}` (or any message with `"confirm": true`) to start it. Replies
carry `job_id` and `world_id` when a job starts. `actions` lists each tool call and its result, for the interface.

What it understands:
- create: "create a world of …", "quick draft: …" (keyframe only), "… with 12 steps"
- photos and videos: "turn this photo/video into a world", with `upload_id`
- expand: "expand the world by 6 steps"
- edit: "remove the chair", "move the sofa left by 50 cm", "make the table red", "paint the walls light blue",
  "regenerate the lamp as a brass floor lamp"
- export: "export it as glb and ply"
- tour: "render a 5 second orbit video"
- other: "evaluate the world", "describe the world", "list my worlds", "status", "cancel", "help"

It refers to the last world and job of the session ("it", "the world"). It can also use a world id, or a title
("the kitchen world"). It asks which world when that is unclear. It does not delete worlds.

Limits:
- The planner is rule-based. It understands these command families and answers "I didn't understand" otherwise.
  It is not a general chatbot.
- A language-model planner (a local model, or a paid API once the owner authorizes it) can replace it behind
  `Assistant.plan()`. The tools, confirmations and memory stay the same.

## Calling it from a web page

```js
const API = "http://127.0.0.1:8787/api/v1";
// 1. upload
const up = await fetch(`${API}/uploads?filename=${encodeURIComponent(file.name)}`, {method: "POST", body: file}).then(r => r.json());
// 2. start
const job = await fetch(`${API}/jobs`, {method: "POST", headers: {"Content-Type": "application/json"},
  body: JSON.stringify({type: "image2world", upload_id: up.id, steps: 0})}).then(r => r.json());
// 3. poll
let j; do { await new Promise(r => setTimeout(r, 2000)); j = await fetch(`${API}/jobs/${job.id}`).then(r => r.json()); }
while (!["succeeded", "failed", "cancelled"].includes(j.status));
// 4. show
const w = await fetch(`${API}/worlds/${j.world_id}`).then(r => r.json());
iframe.src = "http://127.0.0.1:8787" + w.viewer_urls.splats;
```

A page served from another origin (an Emergent.sh preview domain, for example) needs `--cors-origin <that origin>`.
Chrome then asks the local service for private-network permission, and the service grants it for allowed origins.

## Security

- It listens on 127.0.0.1 by default.
- Browser calls are allowed only from localhost origins and the `--cors-origin` list.
- A token protects every route except `/health` and `/openapi.json`.
- File paths are resolved inside the world folder. `..`, absolute paths, drive letters and hidden files are refused.
- Uploads are checked by extension and by content (magic bytes; images are decoded once). They are stored under a
  generated id.
- Paid providers stay disabled. The engine's fail-closed spend guard and its compute limit apply to every job.
  Over-limit requests fail with `400 over_budget` before anything runs.

## Known limits (2026-12-10)

- **Hardware.** Speeds are a CPU's. `/capabilities` reports which jobs fit in the machine's RAM.
  - `text2world` and expansions need the text-to-image and inpainting models: about 6 GB of weights and up to
    ~10 GB of RAM. They do not fit the owner's 7.7 GB laptop. Run them on a bigger machine (Claude Duet's
    environment or a cloud session).
  - `image2world` with `steps: 0`, `export`, box `edit`s, `render_path` and the library run on the laptop.
- **Models.** `evaluate` downloads SigLIP and CLIPSeg the first time. Text-query edits download CLIPSeg.
- **Progress.** It is polled. There is no push channel (WebSocket or server-sent events) yet.
- **Uploads.** One raw body with a Content-Length. No multipart, no chunked transfer, no resumable uploads.
- **Users.** One owner. There are no accounts, quotas or multi-tenant storage yet.
- **Viewers.** The mesh viewer loads three.js from a CDN. The splat viewer has no dependencies.
