# Orbis homepage, round 4: a brand-new design on the InVideo reference's structure

Written 2026-12-10, session 5. This is a **separate, brand-new project**. Its preview route is `round-4/`
(http://localhost:8765/round-4/index.html when the preview server runs).

The owner's message (Message 7, "ORBIS — BRAND-NEW WORLD-CLASS HOMEPAGE DESIGN DIRECTIVE") is quoted word for word in
`docs/WEBSITE_DESIGN_BRIEF.md`. What follows is the working brief.

> **Owner update (2026-12-10, after this brief was written):** "both going, but I like to see the NVIDIA style homepage. That's what I'm mostly focusing on. But you can make it a dark background if you choose to, if you think it looks best." ("NVIDIA style" means this InVideo-style homepage.)
>
> So for round 4 only, a dark background is allowed when it looks best: rich and welcoming, never depressing black, brown or gray. Round 4 is the owner's main focus. The reference screenshot is saved, git-ignored, at `deliverables/reference/invideo-home.webp`.

## 1. Brand-new means brand-new

The owner must not see any earlier Orbis homepage in this one. Do not reuse the visual language of:
- **Round 1:** dark umber, linen and daylight; Jost.
- **Round 2:**
  - "Daylight studio": white with cobalt `#2f45ff`, a sun-yellow accent and an app sidebar; Albert Sans.
  - "Golden hour": a sky-to-apricot gradient, world orbs with parallax; Fraunces and Figtree.
- **Round 3** (in progress elsewhere, on the Higgsfield app-home layout with a left sidebar):
  - "Daylight horizon": a morning-sky hero, a horizon line, porcelain surfaces, a sun-colored Generate button and
    arched "world windows";
  - "World orbs": real worlds as glass orbs on a pearl ground, colors taken from the worlds.

So none of these: sky or horizon or sun motifs, orbs, spheres or portholes, sunset gradients, cobalt-on-white app
shells, umber or dark palettes, arches, or those typefaces. Find a different idea, palette, type and signature.

What may be reused:
- functional infrastructure: `design/tools/shoot.js` and the preview server;
- Orbis's real output pictures, as honest evidence of what Orbis makes. Present them in a new way.

## 2. The reference: the InVideo "AI video generator" homepage

Study its structure, never its look. It is a dark page; Orbis stays bright, because the owner has always ruled out
depressing black, brown or gray backgrounds. Never reuse its wording, brand, logos or artwork. From top to bottom:

1. **Navigation header**, one clean row:
   - logo at the left;
   - five or six text links in the center (product areas, resources);
   - at the right, "Login" as text and "Sign up" as a small filled button.
2. **Hero**, centered:
   - a large two-to-four-word title (InVideo uses "AI video generator", about 56 px), then a one-line subtitle;
   - a cinematic photograph bleeding in from the side behind it;
   - an **integrated prompt box** about 600 px wide and about 110–120 px tall:
     - a placeholder on top;
     - a bottom row of small controls (attach "+", a mode or model pill, an options pill), with a
       "Generate" button at the right;
   - one tiny line under the box.
3. A **logo strip** ("Trusted by ..."). **Orbis has no customers or partners, so leave this out or replace it with
   something true.** Never fake logos.
4. **"... with full creative control"**: three alternating rows (picture left and text right, then the other way
   round), each with a short title and two or three lines of text, ending in one CTA button.
5. **"Four easy ways to create ..."**: a title, a subtitle, then four cards in a row (picture plus label plus one line):
   Text to video, Image to video, Video to video, First and last frame.
6. **"From films to ads in one ... maker"**: four alternating use-case rows (Storytelling, Ads & campaigns, Faceless
   videos, Music videos), then a CTA.
7. **"How to make ...?"**: two columns. The title and a button sit on the left; five numbered steps sit on the right.
8. **"200+ AI models in one place"**: a grid of model names with icons, then a CTA. **Do not invent models for Orbis.
   Only the open models Orbis really uses may appear** (`docs/STATUS.md` and `orbis/registry.py`).
9. **"Discover more"**: rows of pill chips.
10. **FAQ**: an accordion of five questions.
11. **Blog cards**: four, with pictures.
12. **"Compare ... models"**: one chip.
13. **Footer**: six link columns, app badges, a bottom bar.

Generous, even spacing throughout, one consistent rhythm, quiet chrome, centered section titles.

## 3. The stages and where we are

1. **Stage 1:** establish an entirely original artistic direction. Decide it and write it down, briefly.
2. **Stage 2, now:** build ONLY the navigation header, the hero and the generation prompt box, to final quality, at
   desktop, laptop, tablet and phone sizes. Then **STOP for the owner's approval**.
3. Stage 3: the feature and creative-control sections (items 4 and 5 above).
4. Stage 4: the rest (use cases, how-to, technology, discover, FAQ, resources, footer).
5. Stage 5: full inspection and refinement; final desktop, tablet and phone previews.

Nothing is merged or deployed without approval. Silence is not approval.

## 4. Orbis, and what the hero must say

Orbis turns text, a single photo or a video into a 3D world you can walk around, keep growing and export. It is
an engine, not an API wrapper, and it runs on an ordinary computer with commercially licensed open models.

Its audience: game developers, filmmakers, designers, architects, 3D artists and everyday creators. Its
benchmark: World Labs' Marble.

Only these labels are allowed, never anything stronger:

| Capability | Label |
|---|---|
| Text → world (interiors), photo → world, growing a world | Available |
| Exports: GLB with collider, PLY, .splat, 360° panorama | Available |
| Quality checks on every world | Available |
| Video → world, outdoor worlds, editing with words, Godot scene, web viewer / walk mode | Preview |
| Unity and Unreal export | Planned |

Never show prices, credits, customer counts, logos, ratings, reviews, testimonials, community activity or invented
results. Demonstration content is labelled as such.

**Prompt box.** "Describe the world you want to create", with:
- "+" to upload a photo or video;
- a clear Text / Photo / Video choice, with Video marked Preview;
- a scene type (Interior; Outdoor marked Preview);
- an attractive Generate button.

Its placeholder ideas come from real prompts in `round-3/media/worlds.json`, for example "a sunlit greenhouse cafe
with hanging plants, white iron frames, pastel tiles and small marble tables".

## 5. Pictures

Use real Orbis output only. The pictures are in `../round-3/media/` (`worlds.json` lists each one's prompt, seed,
status and colors):
- 18 first views, 512 x 512;
- 3 proof renders of one real world.

Show them in a new way: no orbs, no arches. Label them honestly, for example "The first view Orbis made from this
prompt".

They are only 512 px, so never show one wider than about 560 CSS px, and never upscale them or fake detail. A
full-bleed photographic hero is therefore not possible: make the hero's art from type, color, shape and original
SVG or CSS artwork, composed with real pictures at honest sizes. Original illustration is welcome where it explains,
for example the step from a flat picture to a 3D space.

## 6. Build rules

- **Files.**
  - The stage-2 page is `design/homepage-concepts/round-4/index.html`, self-contained with inline CSS and JS.
  - Pictures go by relative path `../round-3/media/<file>`.
  - Google Fonts only (OFL), with fallbacks. No frameworks or CDNs.
  - Icons: your own inline SVG line icons, in one consistent style. No emoji.
- **Accessibility.**
  - Real `<button>`, `<a href>` and `<label>`; visible keyboard focus; alt text taken from each prompt.
  - Respect `prefers-reduced-motion`. At most one orchestrated motion moment.
  - Contrast at least 4.5:1; text never below 13 px; touch targets at least 44 px on touch sizes.
- **Sizes.** Desktop 1440 and 1280, tablet 834, phone 390. No sideways scroll anywhere. The phone is composed on
  purpose, with a menu button and drawer for the navigation.
- **Below the hero for now:** only one quiet line, "Concept, stage 2: navigation and hero. The sections below follow
  after approval." Compose the first screen so it still looks finished.
- **Screenshots:** from the repo root,
  `NODE_PATH="$USERPROFILE/DevTools/design-tools/node_modules" node design/tools/shoot.js design/homepage-concepts/round-4/index.html deliverables/shots/round-4/<prefix> 1 desk laptop tablet phone`.
  They go under `deliverables/shots/round-4/` (git-ignored).
- **What reads as generic:** see `round-3/BRIEF.md` section 6 and the Frontend Design guidance. That means no cream
  with a serif and clay, no near-black with neon, no SaaS card kit, no tracked caps eyebrows, no "01/02/03", no
  accented word in a headline, no gradient washes, no purple or iridescent gradients.
