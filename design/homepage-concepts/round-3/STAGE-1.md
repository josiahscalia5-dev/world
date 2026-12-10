# Round 3, stage 1: two upper-homepage concepts

Written 2026-12-10, session 5. This file adds to `BRIEF.md` in this folder (constraints, reference measurements,
capability labels, pictures, build rules and what reads as generic). Where the two differ, this file wins.

## What changed

The owner's newest directive ("ORBIS — ELITE HOMEPAGE DESIGN & DEVELOPMENT DIRECTIVE", 2026-12-10, session 5) asks
for strict stages, each with an approval stop:

1. **Stage 1, now:** two strong creative directions, shown only as focused concepts of the **upper homepage**.
   - Stop and wait for the owner's approval. Silence is not approval.
2. Stage 2: build only the approved upper homepage (navigation, welcoming area, background, creation prompt box).
   Real preview and screenshot, then stop for approval.
3. Stage 3: featured capabilities, trending worlds, community creations and world categories. Then stop.
4. Stage 4: professional refinement with the strongest design and review tools.
5. Stage 5: final desktop and mobile previews for approval. Nothing is merged or deployed without approval.

The owner does not want usage spent on a whole homepage in a direction they might reject. So in stage 1, build the
upper homepage only, but build it to final quality.

The owner wants the page to feel: exceptionally luxurious and high-class; cheerful, friendly and welcoming;
exciting, immersive and imaginative; beautiful; extremely clean and professionally organized; modern and polished;
creative without being childish; spacious, balanced and uncluttered; original and memorable. Backgrounds, images,
colors, type and components must blend together. Avoid depressing colors, messy backgrounds, excessive effects,
oversized components and generic AI-made design.

## What to build: the upper homepage only

Keep the reference's organization (`BRIEF.md` section 2).

- **Navigation.**
  - Desktop and laptop (1024 px and wider): the left sidebar.
    - brand row: an original Orbis mark and wordmark, plus a collapse icon;
    - "New world" as the first, primary row;
    - Search, Explore (featured and trending worlds), Templates, Community, My worlds;
    - a quiet group of example recent worlds, marked as examples;
    - at the bottom, a highlighted pill and a sign-in row. There are no user accounts yet, so a "Sign in" button
      is more honest than a fake user.
  - Below 1024 px: a top bar with the mark, a menu button that opens a drawer, and one action.
  - Honesty:
    - Community does not exist yet: label it "Soon", never as if creations exist.
    - "Trending" has no real data yet: describe Explore without numbers.
    - No prices, credits, discounts, counts, ratings or invented users.
- **Top-right utility** (desktop): one or two quiet controls, for example "Docs" and "Sign in".
- **Hero panel:** the welcoming area.
  - its background, which carries most of the identity;
  - the brand mark;
  - one welcoming question headline. Write your own: never "What are we creating today?";
  - the **composer**, at the reference's proportions: about 600 x 100–120 px on desktop, radius about 20–24 px.
    - a placeholder taken from real prompts in `media/worlds.json`;
    - a bottom row with "+" (upload a photo or video), a clear Text / Photo / Video choice (Video marked Preview), a
      scene-type picker (Interior; Outdoor marked Preview), and an attractive Generate button;
  - a row of four or five quick chips, with honest labels.
- **Below the hero:** nothing yet. End the page with one quiet line, for example "Concept, stage 1: the upper
  homepage. The sections below follow after approval." Design the space so the first screen still looks
  composed, not cut off.
- **The phone (390 px):** composed on purpose.
  - the top bar;
  - the brand moment;
  - the headline on at most two or three lines;
  - the composer, full width inside comfortable margins, with no cramped row: its controls may wrap into two tidy
    rows;
  - the chips as a native horizontal scroller (`overflow-x: auto`, `scroll-snap`) or two tidy rows.
- **Motion:** at most one orchestrated moment, off under `prefers-reduced-motion`.
- **Pictures:** real Orbis first views only (`media/`), labelled honestly wherever they appear. Show none wider
  than about 560 CSS px.

## Render sizes and presentation

`node design/tools/shoot.js <page> <prefix> 1 desk laptop tablet phone` renders:
- desk 1440x900, laptop 1280x800, tablet 834x1112, phone 390x844;
- it prints page height, sideways overflow, webfont status and console errors.

The owner will see the desktop first screen and the phone first screen, side by side. Both must be beautiful on their
own.
