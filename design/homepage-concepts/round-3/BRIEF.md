# Orbis homepage, round 3: design brief

Written 2026-12-10, session 4. This brief adds to `docs/WEBSITE_DESIGN_BRIEF.md`, which holds the owner's earlier
messages word for word and the capability labels. Where they differ, this brief wins. It is not a spec to copy
from: it fixes the constraints and leaves the design calls to the designer.

## 1. What the owner asked for today, word for word

> ORBIS — PREMIUM WEBSITE DESIGN DIRECTIVE
>
> I want you to act as my elite professional website designer, senior UI/UX specialist, creative director and frontend design engineer.
>
> Carefully study my attached homepage reference. I particularly admire its cleanliness, organization, layout, structure, proportions and professional presentation.
>
> I want my Orbis homepage to have a very similar overall layout and structure, without directly copying the reference website or its visual identity.
>
> I want YOU to make the creative decisions.
>
> Do not expect me to determine the colors, typography, graphics, backgrounds, animations, branding or individual design details. Independently study Orbis, understand our platform, its purpose, capabilities and target audience, and determine what you genuinely believe would be the most beautiful and appropriate design for our business.
>
> My expectations are that the homepage feels:
>
> - Exceptionally premium and high-class.
> - Modern, sophisticated and polished.
> - Beautiful, attractive and visually engaging.
> - Friendly, exciting and welcoming.
> - Extremely clean, organized and professionally balanced.
> - Distinctive, memorable and original.
> - Free from unnecessary clutter and awkward proportions.
>
> Maintain a very close relationship to the reference's overall organization, while developing an original visual identity for Orbis.
>
> I want a website that looks as though it was designed by an exceptional, world-class professional design agency, rather than a generic AI website builder.
>
> [...] Independently explore creative concepts, critically evaluate your own work, render actual website previews, inspect screenshots and refine the designs until they meet an exceptionally high professional standard.
>
> Present your strongest design concepts, explain which one you personally recommend for Orbis and why, and show actual desktop and mobile previews.
>
> Do not modify the existing production website until I approve the design. Preserve all existing Orbis functionality and development progress. Do not purchase additional services, subscriptions or external credits without my authorization.

Still in force from the earlier messages (see the appendix of `docs/WEBSITE_DESIGN_BRIEF.md`):
- **No depressing black, brown or gray backgrounds.** All six earlier references were dark and so is today's. Follow
  the reference's *structure*, never its palette.
- Cheerful, friendly, welcoming, luxurious, classy, creative, immersive, "playful without appearing childish".
- A compact, elegant prompt box with clearly organized **Text, Photo and Video** options, an upload button and an
  attractive Generate button. Never wide, stretched, bulky or oversized.
- No unnecessary cards, excessive gradients, distracting glowing borders or oversized elements. Nothing crowded or
  randomly placed.
- A featured world templates section and a Discover worlds section.
- Responsive: do not just stretch or shrink the desktop layout. Desktop, laptop, tablet and phone each look designed.
- Original Orbis branding: logo, colors, type, icons, buttons, backgrounds. Never copy another company's site, branding
  or assets.
- Honesty: "Do not fabricate customer statistics, reviews, partnerships or AI generation results." "Clearly
  distinguish design mockups from actual working functionality." "Clearly identify experimental or upcoming features."
- Use American spelling in copy (color, parlor).

## 2. The reference: Higgsfield "Supercomputer" app home

The file is `deliverables/reference/higgsfield-supercomputer-home.png` (2048x1366, a Mobbin capture). It is git-ignored
on purpose: never copy it into the public repo, and never reuse its logo, wordmark, lime-on-black palette, condensed
all-caps headline style, badges or imagery. What to keep is the organization. Proportions below are measured from the
image and given in CSS px at a 1440 px wide window (approximate):

- **Left sidebar, about 200 px wide (14 %).**
  - Top: a workspace switcher (logo tile, name, up/down chevron) and a collapse icon.
  - Primary nav, six rows about 45 px apart, each an 18 px line icon and a 16 px label: New task (with a "+"),
    Search, Games (a NEW tag), Marketplace, Customize, Files.
  - A quiet group label ("Chats", with a chevron) and its recent items.
  - Bottom: a highlighted plan pill and the user row (avatar, name, theme switch).
- **Main column** starts about 45 px right of the sidebar. A small utility pill and an icon button sit top right.
- **Hero panel**, about 360 px tall, spanning the main column, a softly different surface with rounded lower corners.
  Everything in it is centred:
  - a brand tile (about 44 px);
  - a one-line question headline, about 32 px;
  - the composer, about 600 x 100 px with a 22 px radius: placeholder top left; a bottom row with "+", a mode
    dropdown and, at the right, a model dropdown and a round 44 px send button;
  - a row of five quick-action chips, about 40 px tall, icon plus label, one with a small tag.
- **Section 1: "What it can do".** A left-aligned title, then one row of four cards about 230 px tall: one double-width
  card with a full-bleed image, a tag, a two-line caption and a pill button; three single cards, each with a tag, a
  picture and a two-line caption.
- **Section 2:** a small colored icon tile beside the title, then a wide panel holding two groups of three tall
  rounded pictures.
- Generous, even gutters (about 16 px between cards, 60–70 px between sections); one radius family; quiet chrome;
  the pictures carry the color.

## 3. Orbis, for the designer

Orbis turns text, a single photo or a video into a 3D world you can stand in, walk around, keep growing and export.
It is an engine, not an API wrapper; it runs on an ordinary CPU with commercially licensed open models. Audience: game
developers, software developers, designers, 3D artists, filmmakers, architects and everyday creators. The owner's
benchmark is World Labs' Marble and Atlas.

Capability labels the site may show (from `docs/STATUS.md` section 7; never stronger):

| Capability | Label |
|---|---|
| Text → world (interiors), photo → world, growing a world (expansion) | Available |
| Exports: GLB with collider, PLY, .splat, 360° panorama | Available |
| Quality checks on every world | Available |
| Video → world, outdoor worlds, editing with words, Godot scene, web viewer / walk mode | Preview |
| Gameplay or animation video modes, Unity and Unreal export | Planned |

Never show prices, discounts, credits, customer counts, reviews, partner logos, ratings or invented results.

## 4. The pictures: real Orbis output only

`design/homepage-concepts/round-3/media/` and its `worlds.json` (made by `round-3/tools/make_media.py`):
- **18 first views** (512 x 512). Each is the first picture the real text-to-world step made from a prompt: the
  view a world grows from, not a finished 3D world. Label them that way, for example "The first view Orbis made
  from this prompt". `worlds.json` gives each one's prompt, seed, seconds, scene type, status, a CSS
  object-position (`focus`), mean color (`tint`), a colorful `accent` and `luminance`.
  - Bright, lead with these: ice-cream-s21 (0.58), playroom-s21, bakery-s7 and -s21, beach-house-s7 and -s21,
    greenhouse-cafe-s7 and -s21 (0.41–0.47), space-lounge-s7 (blue).
  - Colorful but darker, use smaller: underwater-s7, riad-s21, art-studio-s7.
  - Dark, use sparingly or not at all: tea-room-s21, deco-lounge-s7, alpine-cabin-s21 (luminance about 0.2).
  - Outdoor ones (riad, space-lounge, underwater) carry status "Outdoor (Preview)".
- **3 proof renders** of one real generated world (a living room built from one sentence): a walk-in camera view
  rendered from its splats, its colorless mesh ("clay") and an orbit still. They prove the worlds are real 3D, but
  they are gray and brown, so use them small and only where that proof matters.
- Contact sheet of all 40 views, including the rejected dark ones: `design/homepage-concepts/gallery/sheet.jpg`.
- The sources are only 512 px wide. Do not show any picture wider than about 560 CSS px. Never upscale tricks,
  filters that fake detail, or a stretched panorama.
- Do not use the 360° panorama in `results/`: it is brown, with visible artefacts.

## 5. Build rules

- One self-contained page per concept: `design/homepage-concepts/round-3/<slug>.html`. Inline CSS and JS, data inline
  (a `file://` page cannot fetch JSON). Pictures by relative path `media/<file>`. No frameworks or CDNs; fonts from
  Google Fonts (`fonts.googleapis.com/css2`, OFL families only) with fallbacks.
- Icons: your own consistent inline SVG line icons (one stroke width, one corner style). No emoji, no icon fonts.
- Required regions, in the reference's order: sidebar; top-right utility; hero panel with brand mark, question
  headline, composer (Text / Photo / Video with Video marked Preview; "+" upload; scene type; Generate) and quick
  chips; "What Orbis can do" row (1 wide + 3 cards, honest labels); a Discover worlds section; a featured world
  templates section; footer with the honesty line. You may merge or reorder sections 2–4 only if the reference's
  organization stays recognizable.
- Mark the page as a concept mock-up once, quietly (for example in the sidebar foot and the footer). Example sidebar
  items (recent worlds, a user) are marked as examples.
- Widths: 1440 and 1280 desktop, 834 tablet, 390 phone. Below about 1024 px the sidebar becomes a top bar with a
  menu drawer. No sideways scroll at any width; text never below 13 px; touch targets at least 44 px on touch sizes;
  visible keyboard focus; real `<button>`, `<a href>`, `<label>`; alt text from each prompt; `prefers-reduced-motion`
  respected; contrast at least 4.5:1 for text.
- One orchestrated motion moment at most (for example the placeholder typing real prompts, or one gentle hero
  movement). No scroll-triggered reveals; everything is visible at load.
- Screenshots: from the repo root,
  `NODE_PATH="$USERPROFILE/DevTools/design-tools/node_modules" node design/tools/shoot.js design/homepage-concepts/round-3/<slug>.html <out-prefix> 1 desk laptop tablet phone`
  (set `TILES=1` for viewport-height tiles of the full page). It drives the installed Chrome and prints page height,
  sideways overflow, webfont status and console errors. Write screenshots under `deliverables/shots/round-3/` (git-ignored),
  never into the repo's tracked folders.

## 6. What reads as generic here (avoid unless there is a real reason)

From the frontend-design guidance and the owner's rejections:
- white page with one timid blue accent (round 2 concept 1 was this);
- cream background with a serif display and a clay or terracotta accent; near-black with one neon accent;
- the SaaS card kit: everything chopped into identical rounded cards with the same soft gray shadow, gradient washes
  as decoration, purple or iridescent gradients, glowing borders;
- tracked all-caps eyebrows above headings, "01 / 02 / 03" numbering that is not a sequence, middle-dot meta strings,
  "→" appended to every button, monospace data labels, one accented word in a headline;
- fade-and-slide-up on every section, hover lifts on every card;
- Bricolage Grotesque, Space Grotesk with Inter, Playfair, Poppins, Montserrat as the "safe" choices.
