# Checkpoint: where the work stands right now

The working session updates this file at every step. The autosave loop (`tools/autosave/orbis_autosave.sh`) copies it
into `deliverables/handoff/ORBIS_CONTINUE.md` and `%USERPROFILE%\Downloads\ORBIS_HANDOFF\` every 5 minutes, so the
next session (or the next Claude account) can pick up from here.

**Last updated:** 2026-12-10, session 5 (local Windows laptop). **Branch:** `design/homepage-r3`. It is a design
branch made from `claude/practical-tesla-d2761u` at `9f23f2f`. Nothing is merged without the owner's approval.
Session 6 (about 16:50 the same day) only added the backup and sync section below. The design status is still
session 5's.

## FIX FIRST: independent review findings (2026-12-10, about 19:40; usage ran out before the fixes)

Two reviewers checked the engine service. **Until item 1 is fixed, run `python -m orbis serve` only with
`--token`.** Without a token, any web page can send it requests.
1. HIGH, `orbis/service/api.py` `_handle`: no CSRF or DNS-rebinding defence. Fix:
   - 403 when the Host is not 127.0.0.1, localhost or [::1];
   - 403 for POST, PATCH and DELETE requests from an Origin that is not allowed;
   - require `Content-Type: application/json` on JSON bodies and octet-stream/image/video on uploads;
   - refuse UNC and `\\?\` paths in `store.import_dir`.
2. HIGH, `assistant.py`:
   - `_resolve_world` title matching can catch the edit object. Prefer the session's last world, and say so when
     that world is still pending.
   - The render, export, evaluate and expand rules fire before the create rules ("create a world with a video
     wall" starts a render). Anchor them to the start of the message and check create phrasing first.
   - Video2WorldJob forbids `prompt`, so drop it for video uploads.
3. MEDIUM: the `web` viewer's Mesh button loads `export/web/world.glb`, but the GLB is in `export/`. Copy or
   hardlink it. `export/viewer.html` is a three.js + Spark splat viewer that needs `world.ply`, not a GLB mesh
   viewer: fix `docs/API.md` and the `viewers.mesh` key.
4. MEDIUM: DELETE while a job or a download uses the world half-deletes it on Windows. Return 409 if any job
   references it, and use os.rename only.
5. MEDIUM: no single-instance lock on `--home`. A second service marks live jobs failed. Add a `service.lock` and
   `SO_EXCLUSIVEADDRUSE`.
6. MEDIUM: orphan workers survive a service crash on Windows. Use a Job Object with KILL_ON_JOB_CLOSE.
7. LOW:
   - the supervisor loop needs a try/except around each iteration;
   - drain the request body before sending errors;
   - pending worlds with no job need marking at startup;
   - fail a regenerate that resolves nothing;
   - reject expand for worlds without `meta.plan` (video worlds);
   - move-amount parsing: units, numbers before the direction.
- Review details: workflow journal `wf_210ccb2b-7fc` in this session's folder.
- The real-model run of the integration branch (`ORBIS_E2E=1 tests/test_service_e2e.py`) was still running when
  usage ran out. Re-run it to confirm the post-processing import fix.

## Integration of Claude Duet's `ef22c63` (2026-12-10, about 18:45, session 6)

- Duet pushed `duet/job-service-lighting` (`ef22c63`) to GitHub with four packages: job service, lighting,
  navigation and bundles. Its 48 tests pass on this Windows laptop too.
- **Overlap:** both agents built `orbis/service/`. On branch `integration/duet-ef22c63` (worktree
  `C:\Users\josia\Orbis-worktrees\integration`, local only):
  - `orbis/service/` stays the engine service;
  - Duet's job service moved unchanged to `orbis/jobservice/`;
  - Duet's post-processing is shared in `orbis/postprocess.py` and runs inside the engine service;
  - worlds save and restore through the API as `.orbisworld` bundles.
- **Coordination rules, ownership and claims:** `docs/COORDINATION.md`. Findings for Duet are in it: the lighting
  "sun" rule on single-view worlds, and stopping child processes on Windows.
- **Nothing is merged into main and nothing is pushed.** The repo is still public. Waiting for the owner's
  approval, and the owner's choice of which job service stays.

## Owner directive (2026-12-10, about 18:00): engine work only

The owner builds the homepage and workspace designs separately in **Emergent.sh** and will integrate them later
tonight. Until then: **no homepage or workspace design work**. Develop the engine's real features: assistant and
agents, text/image/video to world, reconstruction, exploration, editing, assets, save/load/export, backend and
pipelines, quality. Keep everything modular so the Emergent.sh pages plug in without rebuilding. Nothing
placeholder; test everything; document limits; no purchases.

**Session 6 engine work (branch `sync/pc-latest`, local only while the repo is public):**
- **Engine service** `orbis/service/`: a stdlib HTTP API (`python -m orbis serve`, port 8787) with uploads, a
  persistent job queue (each job in its own worker process; cancel; restart recovery), a copy-on-write world library
  (import, rename, tag, delete to trash), file downloads with Range, an OpenAPI description, CORS for localhost plus
  `--cors-origin`, Chrome private-network preflight, and an optional token with signed file paths.
- **Orbis assistant** `orbis/service/assistant.py`: plain English becomes real jobs (create, photo/video, expand,
  remove/move/recolor/regenerate, export, tour video, evaluate, describe, list, status, cancel). Long jobs need a
  yes, and each session remembers its last world and job. The planner is rule-based, with no language model yet.
- **Splat viewer export**: the new `web` format writes the engine's own WebGL2 splat viewer. It existed but was
  never exported.
- `Engine.run(..., export_formats=...)` chooses export formats.
- The integration guide for the Emergent.sh pages is in **`docs/API.md`**.
- Tests: the 116 existing ones pass; the new ones are `tests/test_service.py` (10) and `tests/test_assistant.py` (5).
  The real end-to-end photo run through the API is `tests/test_service_e2e.py` (`ORBIS_E2E=1`).

## Backup and sync status (2026-12-10, about 17:00, session 6)

Session 6 did only backup, sync preparation and handoff. It followed Claude Duet's sync steps in the doc "Orbis
engine review and roadmap". It changed no engine code and no design page.
- **The GitHub repository is public.** This was checked at 16:31 local without credentials. The owner's rule: upload
  nothing more until it is private. Nothing was pushed.
- Full local recovery backup: `%USERPROFILE%\OrbisBackups\2026-12-10_pre-sync\`. It holds a byte-identical copy of
  this folder without `.venv`, a git bundle of every ref, the uncommitted changes as a patch, the venv package list
  and `MANIFEST.md`.
- Local-only sync branch, named as Claude Duet asked: `sync/pc-latest`. It is `design/homepage-r3` plus this working
  tree: round-3 `horizon.html` and `orbs.html`, `round-4/BRIEF.md`, this file and `docs/WEBSITE_DESIGN_BRIEF.md`.
  HEAD, the index and the working tree were left as they were.
- For Claude Duet, in `%USERPROFILE%\OrbisBackups\2026-12-10_pre-sync\for_claude_duet\`: `orbis_all.bundle` (every
  branch, `sync/pc-latest` included) and private zips of the git-ignored files. The owner uploads them in Duet's
  chat, never to GitHub.
- Cloud check: everything cloud session 3 pushed is here (GitHub `9f23f2f`, the worktree heads in its bundle and its
  `source/` copy). Its record in the handoff zip ends at 15:09 UTC. Anything it did after its last push at 15:14 UTC
  exists only in that cloud session ("Continue previous session"). The same goes for the round-4 session: if it
  built anything (`round-4/index.html`, `DIRECTION.md`, `PROGRESS.md`), it is not here. Only `round-4/BRIEF.md` is.
- Secret scan of everything that would be uploaded, and of all history: no keys, passwords or personal emails.
- Push only after the owner makes the repository private: `git push -u origin sync/pc-latest`. Then check that
  `git ls-remote origin refs/heads/sync/pc-latest` prints the same hash as `git rev-parse sync/pc-latest`.
- Details: `deliverables/handoff/SYNC_HANDOFF_2026-12-10.md` (git-ignored). Copies are in the backup folder and in
  `Downloads\ORBIS_HANDOFF\`.

## The task now

Homepage **round 3**, run as the owner's staged process: Message 6, "ELITE HOMEPAGE DESIGN & DEVELOPMENT DIRECTIVE",
quoted word for word in `docs/WEBSITE_DESIGN_BRIEF.md`.
1. **Stage 1, now:** two creative directions, shown only as upper-homepage concepts. Then **stop and wait for the
   owner's approval**. Silence is not approval.
2. Stage 2: the approved upper homepage. Stop.
3. Stage 3: featured capabilities, trending worlds, community creations and world categories. Stop.
4. Stage 4: refinement.
5. Stage 5: final desktop and mobile approval. No merge or deploy without approval.

The rules for each stage:
- Follow the organization of the Higgsfield "Supercomputer" reference, with an original, bright Orbis identity.
- Present nothing nonexistent as real. Community and trending have no real data yet.
- Briefs: `design/homepage-concepts/round-3/BRIEF.md` and `round-3/STAGE-1.md`.

## Done

- Session 4:
  - repository cloned, environment built, 116 tests pass;
  - round-3 brief written;
  - 18 real first views and 3 proof renders collected in `round-3/media/`;
  - `design/tools/shoot.js` made to work on Windows.
  - Its art directors were cut off by the usage limit before they wrote anything.
- Session 5:
  - The 5-minute local autosave and handoff loop.
  - The design branch `design/homepage-r3`.
  - Design tools verified (details in `docs/WEBSITE_DESIGN_BRIEF.md` section 6):
    - Playwright works: both `shoot.js` and the Playwright MCP plugin.
    - shadcn/ui MCP is installed at local scope and verified with a real registry search.
    - 21st.dev MCP is written to `.mcp.json` and waits for the owner's API key (env var `API_KEY_21ST`) and approval.
    - The Figma plugin is offered as a card; the owner adds it and signs in.
    - Taste Skill, Impeccable and UI/UX Pro Max are not available (community GitHub projects, installed only on the
      owner's yes).
    - Mobbin is not accessible.
  - Live preview: `.claude/launch.json` serves `design/homepage-concepts/` at http://localhost:8765, and
    `round-3/stage-1.html` shows both concepts live.
  - A whole-page run of three directors was stopped as soon as Message 6 asked for stages. No files had been written.

## Two homepage projects run side by side (both on the design branch, in separate folders)

- **Round 3**: the Higgsfield "Supercomputer" layout, owner's Message 6. Stage 1: two upper-homepage concepts,
  `round-3/horizon.html` and `round-3/orbs.html`. Live: http://localhost:8765/round-3/stage-1.html.
- **Round 4**: a brand-new homepage on the InVideo structure, owner's Message 7.
  - Stage 2: only the navigation header, the hero and the prompt box, in `round-4/index.html`.
  - Its direction note is `round-4/DIRECTION.md`. Live: http://localhost:8765/round-4/index.html.
  - It must share nothing visual with rounds 1–3. Do not merge or mix the two projects.
- Both stop for the owner's approval. Silence is not approval.
- **Owner decision (2026-12-10, about 12:47):** keep both going; **round 4 (InVideo style) is the main focus**;
  round 4 may use a dark background if it looks best. The round-4 session has been told.

## In progress

- Stage 1. Workflow run `wf_2ed6170f-aea` has two art directors building the upper homepage only, then a critic
  compares them:
  - `design/homepage-concepts/round-3/horizon.html`, "Daylight horizon";
  - `round-3/orbs.html`, "World orbs".
- Renders go to `deliverables/shots/round-3/<slug>/s1v*` (git-ignored).
- Round 4: the first art director (workflow run `wf_6ba4d65b-371`) was stopped by Anthropic's safeguards
  (`reasoning_extraction`) about 2 minutes in, before it wrote anything.
  - The likely trigger was in Claude's brief: it asked the designer to write out the directions it weighed and why
    it picked one. Never ask a designer agent for that; ask only for the chosen direction's spec.
  - The safeguard guidance says to continue in a new session. The owner was asked whether to start round 4 in one.
  - Only `round-4/BRIEF.md` exists.
- If the session stops mid-run: the pages on disk are the work. Render them with `design/tools/shoot.js`, fix
  them, and show them. Do not restart the directors.

## Next, in order

1. Apply the critic's fixes, then render and inspect the final desktop and phone first screens.
2. Show the owner both upper-homepage concepts:
   - desktop and phone screenshots, sent as files;
   - the live preview;
   - a private artifact link.
   Recommend one, then **stop and wait for approval**.
3. After approval: stage 2 (the approved upper homepage, built for real), then stop again.
4. Round 4: review the render of the navigation header and hero, fix what is weak, show it (desktop, tablet and
   phone), then stop for approval before any feature section.
5. 21st.dev is connected. The key was saved through a local pop-up into the private local-scope config. Claude's
   health check says Connected, and a free search worked. Its paid tools need the owner's authorization. The 21st
   and Figma plugins are also enabled on the account and load in the next session.
6. Round 4 continues in its own session, "Orbis round 4: InVideo-style nav + hero concept". It records progress in
   `design/homepage-concepts/round-4/PROGRESS.md`.

## Usage warning (2026-12-10, 12:43 local)

The account's 5-hour window was at 84%. It resets at 16:50 local (21:50 UTC). If work stops there, resume as below.

- **Round 3:** both pages exist.
  - `round-3/orbs.html`: latest render `deliverables/shots/round-3/orbs/s1v3-*`.
  - `round-3/horizon.html`: latest render `horizon/s1v1-*` or later.
  - Re-render both with `shoot.js`, review them (the critic may not have run), fix the weak spots, then show the owner.
  - Weak spots Claude saw so far:
    - "World orbs": the orbs look scattered; the colored glows next to the orbs look like smudges; the hero
      background is very pale.
    - "Daylight horizon": the lower half (the sea) is empty; the arched windows crowd the composer's edges.
- **Round 4:** check `round-4/PROGRESS.md` and the round-4 session. Nothing was built before 12:43.

## Rules in force

- No spending: no paid tools, credits, subscriptions or purchases without the owner's explicit authorization.
  - The connectors that spend credits are World Labs, fal.ai, Tripo, Meshy, Marso and OTOY.
  - The paid tools of 21st.dev also need authorization.
- Website honesty: no invented customer numbers, reviews, partners, results or community creations. Mock-ups are
  marked as mock-ups, and the pictures are real Orbis first views, labelled as such.
- The repository is public. Never commit the owner's reference screenshots, chat transcripts or anything under
  `deliverables/`.
