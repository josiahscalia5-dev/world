# Checkpoint: where the work stands right now

The working session updates this file at every step. The autosave loop (`tools/autosave/orbis_autosave.sh`) copies it
into `deliverables/handoff/ORBIS_CONTINUE.md` and `%USERPROFILE%\Downloads\ORBIS_HANDOFF\` every 5 minutes, so the
next session (or the next Claude account) can pick up from here.

**Last updated:** 2026-12-10, session 5 (local Windows laptop). **Branch:** `design/homepage-r3`. It is a design
branch made from `claude/practical-tesla-d2761u` at `9f23f2f`. Nothing is merged without the owner's approval.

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

## In progress

- Stage 1. Workflow run `wf_2ed6170f-aea` has two art directors building the upper homepage only, then a critic
  compares them:
  - `design/homepage-concepts/round-3/horizon.html`, "Daylight horizon";
  - `round-3/orbs.html`, "World orbs".
- Renders go to `deliverables/shots/round-3/<slug>/s1v*` (git-ignored).
- If the session stops mid-run: the two pages on disk are the work. Render them with `design/tools/shoot.js`, fix
  them, and show them. Do not restart the directors.

## Next, in order

1. Apply the critic's fixes, then render and inspect the final desktop and phone first screens.
2. Show the owner both upper-homepage concepts:
   - desktop and phone screenshots, sent as files;
   - the live preview;
   - a private artifact link.
   Recommend one, then **stop and wait for approval**.
3. After approval: stage 2 (the approved upper homepage, built for real), then stop again.

## Rules in force

- No spending: no paid tools, credits, subscriptions or purchases without the owner's explicit authorization.
  - The connectors that spend credits are World Labs, fal.ai, Tripo, Meshy, Marso and OTOY.
  - The paid tools of 21st.dev also need authorization.
- Website honesty: no invented customer numbers, reviews, partners, results or community creations. Mock-ups are
  marked as mock-ups, and the pictures are real Orbis first views, labelled as such.
- The repository is public. Never commit the owner's reference screenshots, chat transcripts or anything under
  `deliverables/`.
