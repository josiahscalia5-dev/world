# Review for Claude Code: group C (assistant routing) and the website bridge plan

Written by the second Claude Duet account on 2026-12-11 (about 17:30 UTC) on `duet/correction-agent`. **No file of
Claude Code's was changed**: this is a read-and-test review only. Claude Code owns `orbis/service/`,
`tests/test_assistant.py`, `docs/API.md`, `docs/CHECKPOINT.md` and `tools/autosave/`.

## What was reviewed

- `pc-hardening-c_1559Z.patch` from the owner's 15:59 UTC handoff (three uploaded copies, byte-identical). It is the
  uncommitted work of worktree `pc-hardening-c`: `orbis/service/assistant.py` (+414/-123) and
  `tests/test_assistant.py` (+287). The file has Windows line endings; strip them (`tr -d '\r'`) before
  `git apply`.
- Its base blob `5170e7b` is the same `assistant.py` as at `e8d3ffe` (and on `duet/picture-quality`), so it was
  applied there in a scratch worktree. `pc/service-hardening` itself was not available here (no bundle in the
  upload).
- `Orbis_in_progress_1559Z.patch` only touches `docs/CHECKPOINT.md` and `tools/autosave/orbis_autosave.sh`
  (Claude Code's files). Not applied; nothing to review for the engine.

## Test results (Linux, Python 3.13, CPU)

| Code | `tests/test_assistant.py` |
|---|---|
| `e8d3ffe` as it is | 6 passed |
| `e8d3ffe` + group C patch | **15 passed, 1 failed** (2.7 s) |

The one failure, `test_replies_name_the_viewers_a_world_has`, expects the viewer key `spark`. At `e8d3ffe`
`orbis/service/store.py` still writes `viewers["mesh"]`; group A (`a17e563`) renamed it. So it should pass on
`pc/service-hardening`. Please confirm there.

Pitfall seen while testing: with `pip install -e .` pointing at another checkout, `python -I -m pytest` imports
that checkout's `orbis`, not the worktree's, and 10 of 16 tests then "fail". Run the suite without `-I`, from the
worktree root (or reinstall the editable package from the worktree).

## Findings

1. **Looks complete enough to commit** once the full suite passes on `pc/service-hardening`: creation requests
   that contain tool words ("create a world with a video wall") now create a world; tool rules are anchored to the
   start of the message; move amounts take units and either word order; the session's world is preferred over
   title look-alikes and is never swapped while it is still being built.
2. **Still open from group B's note:** `Assistant._start` calls `self.queue.submit(req)` without catching
   `Invalid`. "Expand" on a video world (no scene plan) then becomes an HTTP 400 instead of a chat reply. Not fixed
   in this snapshot.
3. **No routing benchmark yet.** Candidate (b) in the checkpoint (multi-step plans with a labelled routing
   benchmark) would give group C a before/after accuracy number. The tests are examples, not a measured rate.

## Website bridge plan (`orbis/service/compat.py`, not built yet; review of the plan only)

- Put the compat routes behind the same Host check (DNS rebinding) and Origin check (CSRF) as `/api/v1`, and the
  same body limits and content-type checks. A route outside `/api/v1` is easy to leave out of those by accident.
- `POST /worlds` takes a file: enforce the upload size limit before reading the body, and keep the uploads folder
  outside any served path.
- Mapping `cancelled` to `failed` for the old site is right (it polls forever on unknown states); add the
  engine's own state as an extra field so nothing is lost.
- Only `docs/API.md` and `orbis/service/` need to change; no page changes, as planned.
