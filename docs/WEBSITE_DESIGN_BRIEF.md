# Orbis website: design brief, decisions and where the work stands

This is the owner's website brief for any session that continues the design work. The owner's own messages are
quoted word for word in the appendix (assembled from the session transcript). Sections 1–5 are the working
summary.

Last updated: 2026-12-10 (end of session 3).

---

## 1. What the owner wants (summary)

**The process, in this order:**
1. Two genuinely different, high-fidelity homepage concepts.
2. Real rendered previews of both, desktop **and** mobile.
3. The owner approves one.
4. Then a dashboard/workspace preview in the approved identity.
5. **Implement only after the owner's authorization.**

Before presenting anything, review it for balance, alignment, typography, readability, spacing, responsiveness and
overall quality. Use screenshots to check your own work.

**Layout:** "Use Grok Imagine as the primary layout inspiration, but do not directly copy its website." The
Grok Imagine screenshot shows the following, and the Orbis homepage needs the same level of organization:
- a left sidebar (Search, Chat, Voice, Imagine, Projects with "New Project", History, avatar at the bottom);
- a "Featured Templates · View All" row of portrait cards, each labelled bottom-left;
- a "Discover" masonry of tall images;
- a compact floating composer: +, the input, an Image/Video toggle, an aspect dropdown and a round ↑ submit;
- "Upgrade" at the top right.

**Homepage must have:**
- elegant navigation with original Orbis branding;
- a featured world templates section;
- a Discover Worlds section showing impressive 3D environments;
- a compact, elegant, floating generation prompt box with clearly organized **Text, Photo and Video** options;
- an upload button and an attractive Generate button;
- beautiful typography, consistent icons and balanced spacing with breathing room.

"Nothing should appear crowded, randomly placed, excessively large or stretched."

**Feel:**
- cheerful, friendly and welcoming;
- luxurious, classy and sophisticated;
- creative, exciting and imaginative;
- exceptionally clean and organized;
- modern, immersive and visually impressive;
- playful without appearing childish.

**Forbidden:**
- "depressing black, brown or gray backgrounds";
- generic templates;
- outdated designs;
- oversized or stretched prompt boxes;
- clutter;
- copying another company's site, branding or assets.

**Identity:** Orbis's own colors, graphics, typography, logo, icons, buttons, backgrounds and visual personality.
The homepage and the dashboard must feel like one premium platform, the way the Dovetail references (images 4
and 5) share one identity.

**Honesty rules (owner's words):**
- "Do not fabricate customer statistics, reviews, partnerships or AI generation results."
- "Clearly distinguish design mockups from actual working functionality."
- "Only advertise capabilities as currently available when they have been genuinely implemented and verified."
- "Clearly identify experimental or upcoming features."

**Costs:** "Do not incur additional expenses without my authorization." Never use the World Labs, fal.ai or
Tripo connectors: they spend credits.

**Tools:** the owner asked for "Frontend Design, Taste Skill, Claude Design and any other available, authorized
professional design tools". The frontend-design skill was used. No skill called "Taste Skill" was available in
session 3; say so if it is still unavailable.

## 2. The reference images

The images are in the handoff zip, `chat-history/user-attachments/`. They are not in this public repository,
because they are screenshots of other companies' websites.
- `user_0001…0005`: Message C's five images, in upload order.
  - Image 1: Higgsfield image page.
  - Image 2: Grok Imagine.
  - Image 3: Higgsfield home.
  - Image 4: Dovetail homepage.
  - Image 5: Dovetail dashboard, which belongs to image 4.
- `user_0006`: the Grok Imagine screenshot, sent again with the round-2 message.

## 3. Round 1 (dark, set aside by the owner's round-2 message)

Folder: `design/homepage-concepts/round-1/`.
- `concept-a.html`: Dovetail-like centred hero.
- `concept-b.html`: Higgsfield-like rail, bento and dock.
- `index.html` and `orbis.css`: umber, linen and daylight palette, Jost type.

Round 1 used the real Orbis living-room world (`.runs/t2w_living_patched`) for the imagery. The owner's round-2
message rules out its dark and brown palette ("no depressing black, brown or gray backgrounds"). Keep it for
reference only.

## 4. Round 2 (bright, in progress at the end of session 3)

### 4.1 Concept 1, "Daylight studio": `design/homepage-concepts/concept-1.html`

Closest to Grok's structure, as an app shell.

**Palette:**

| Token | Value |
|---|---|
| background | white |
| `--mist` | `#f4f6fc` |
| `--ink` | `#141a3a` |
| `--cobalt` | `#2f45ff` (the action color) |
| `--sun` | `#ffc53d` |
| `--mint` | `#1fb57f` |
| `--sky` | `#dbe8ff` |
| `--apricot` | `#ffe2d0` |

**Type:** Albert Sans, Google Fonts, OFL.

**Layout:**
- A left sidebar:
  - brand mark: a cobalt disc with white horizon lines and a sun dot;
  - Search (Ctrl K), Explore, Create, My worlds;
  - "Start from": Text, Photo, Video (Preview);
  - a sign-in card and the Learn links.
- Main column:
  - intro headline "Build a world you can walk into.";
  - Featured templates rail of 3:4 cards with colored glow, label bottom-left and a "Use" chip on hover;
  - Discover worlds: filter chips (All, Cozy, Bright, Fantasy, Studios; the JavaScript filter works) and a masonry
    wall, with the caption "Every picture is the first view Orbis made from its prompt, on an ordinary 4-core
    computer."
- Fixed floating composer at the bottom: + upload, the textarea, Text/Photo/Video modes, the Interior and Standard
  pickers, and a cobalt "Generate" pill.
- Below 1100 px the sidebar becomes a drawer. On phones the Generate button turns round.

### 4.2 Concept 2, "Golden hour": `design/homepage-concepts/concept-2.html`

Worlds as floating orbs in a sunset sky.

**Palette:**

| Token | Value |
|---|---|
| sky gradient | `#a9cdff` → rose `#ffd3df` → apricot `#ffe6cc` → white |
| `--ink` | `#1b2150` |
| `--sun` | `#ffb627` (Generate) |
| `--lagoon` | `#14a89b` |

**Type:** Fraunces (soft optical serif, `SOFT 100`) for display and Figtree for UI, both Google Fonts, OFL.

**Layout:**
- Navigation over the sky.
- Hero:
  - headline "Step into any world you can imagine.";
  - the composer in the hero, with sunshine Generate and "try" chips;
  - glossy world "orbs" floating at three depths, with pointer parallax.
- Featured templates: 4:5 cards with the label below.
- Discover worlds: filters and a 4-column wall with captions below.
- "What you can do today": four honest capability cards.
  - Make a world ✅;
  - Grow it ✅;
  - Edit with words (Preview);
  - Take it anywhere ✅: GLB with collision, PLY, .splat, 360° panorama; Godot in preview; Unity/Unreal planned.
- A docked mini prompt bar appears once the hero composer scrolls away.

### 4.3 State of both files

- The markup, CSS and JavaScript are written, but **the data arrays are empty placeholders**:
  - concept 1 has `WORLDS = []` and `FEATURED = []`;
  - concept 2 has `WORLDS = []`, `FEATURED = []`, `ORBS = []` and `TRY = []`.
- Neither concept has been screenshotted or reviewed yet.

**The data shapes the rendering code expects:**
- World entry: `{id, name, prompt, alt, tags:[...], crop:'1x1'|'4x5'|'3x4'|'5x4', tint:'r g b'}`.
  - Concept 2 also uses `line` (a one-line card subtitle) and `kind` (e.g. "Text to world", "Outdoor, preview").
- `FEATURED` and `TRY` are lists of ids.
- Orb entry (concept 2): `{id, depth:'far'|'mid'|'near', x:'12%', y:'30%', s:'180px', d:9, dl:0}`.

**Image paths:**
- Concept 1: `media/${id}-3x4.jpg` (rail) and `media/${id}-${crop}.jpg` (wall).
- Concept 2: `media/${id}-4x5.jpg` (rail), `media/${id}-1x1.jpg` (orbs) and `media/${id}-${crop}.jpg` (wall).

### 4.4 Imagery: real Orbis output only

`design/homepage-concepts/gallery/` holds 40 first views made by the **real** text-to-world keyframe step:
- the exact pipeline call (`ScenePlanner(...).plan_text(prompt)`, then `models.get("text2image")(plan.keyframe_prompt,
  negative=..., seed=..., width=512, height=512)`);
- Dreamshaper-8 LCM, CreativeML OpenRAIL-M;
- 20 prompts × seeds 7 and 21, about 7 s each on the 4-core CPU;
- script: `gallery/make_views.py`; per-view prompt, seed, scene type and time in `gallery/views.json`; contact
  sheet `gallery/sheet.jpg`.

These are first views (the keyframe a world grows from), not finished 3D worlds. Label them that way on the page:
"the first view Orbis made from its prompt". Say the pictures were chosen from two seeds each.

**Bright and suitable:**
- greenhouse-cafe, ice-cream (pink/mint), beach-house (turquoise, ocean), bakery (pink);
- tea-room (cherry blossom), playroom (yellow), art-studio, deco-lounge (emerald), alpine-cabin (snow views).
- The planner classed these as **exterior**, so label them "Outdoor, preview" (exteriors are 🧪): riad (blue
  tiles), underwater (turquoise), space-lounge (blue planet).

**Too dark or brown (avoid, per the owner):** treehouse, library, castle-hall, music-room, garden-bath,
toy-workshop, pottery, lake-sauna.

### 4.5 Next steps for round 2

1. Choose 14–16 bright views, one seed each.
   - Write `media/<id>-{1x1,3x4,4x5,5x4}.jpg` (quality about 85) into `design/homepage-concepts/media/`.
   - Compute each view's mean color as `tint` "r g b".
2. Fill the data arrays in both concepts: names, prompts, alt text, tags, `line`, `kind`, orb positions.
   - Optionally build 2–3 complete worlds (about 25 min each on CPU: `python -m orbis text2world "<prompt>" --out
     .runs/hp_<id> --steps 40 --seed <seed>`) for orbit videos of featured worlds, marked as complete worlds.
3. Screenshot both concepts at desk 1440, laptop 1280, tablet 820 and phone 390.
   - `node design/tools/shoot.js <html> <prefix> <dsf> [desk laptop tablet phone]` prints overflowX, font load,
     video state and console errors.
   - shoot.js checks only Jost: change the font check to Albert Sans, Fraunces and Figtree.
   - `node design/tools/fullpage.js <html> <out.png>` makes a full-page capture.
   - Critique, fix and re-shoot until overflowX is 0, fonts load and the console is clean.
4. Write `design/homepage-concepts/index.html` as a chooser: both concepts with desktop and mobile previews, the
   recommendation, honesty notes, and the note that Taste Skill was unavailable.
5. Publish or update the private preview artifact:
   - "Orbis homepage concepts", slug `e3a13ab6-b776-4ae8-9d56-c07b3ba0cddb`, version `1796914290-518f`;
   - it still serves round 1, so republish with `mode: "replace"`;
   - an empty design canvas `e3ca295c-c5ba-492b-91d8-5ec7581da6b9` also exists; do not delete it unasked.
6. Send the owner desktop and mobile previews of both concepts and **ask which one to approve**.
7. After approval: the dashboard preview (layout like image 5, the Dovetail dashboard) in the chosen identity.
   Implement only after authorization.
8. Add a "design mock-ups" note to `docs/AUDIT.md` for the fonts: Jost, Albert Sans, Fraunces and Figtree, all
   OFL.

## 5. Capability statuses the website may show

Take these from `docs/STATUS.md` §7, never from memory.

| Capability | Label on the site |
|---|---|
| Text → world (interior), image → world, world expansion ("Grow a world") | ✅ available |
| GLB with collider, PLY, .splat, 360° panorama export | ✅ available |
| QC | ✅ available |
| Video → world | Preview (🧪) |
| Exterior worlds | Preview (🧪) |
| Editing by words | Preview (🧪) |
| Godot scene | Preview (🧪) |
| Web viewer / walk mode | Preview (🧪) |
| Gameplay/animation video modes | Planned (❌) |
| Unity/Unreal export | Planned (❌) |

Never show customer counts, reviews, partner logos or invented generation results.

---

## Appendix: the owner's website messages, word for word

Sent during session 3, in this order. Message 4 is the current brief; where it differs from earlier messages,
Message 4 wins (for example, round 1's dark palette is out).

### Message 1: Computer Use request (2026-12-10T13:43:58.285Z UTC)

> Hey Claude, I would like to use your Computer Use feature on my Windows laptop.
> I want to personally show you a few websites and homepage designs on my computer so you can observe exactly what I like.
> Please study the following:
>
> * Homepage hero design and layout.
> * Cleanliness, spacing and proportions.
> * Typography, colors and visual presentation.
> * The size and placement of the AI generation prompt box.
> * Navigation, buttons and interactive elements.
> * How the homepage feels professional, classy, engaging and welcoming.
>
> I want Orbis to have a similarly polished and attractive homepage, but with its own original identity, branding and creative design.
> Please avoid oversized or stretched form boxes, overcrowded sections and unnecessary visual clutter.
> Before designing anything, please confirm whether you can access and observe my browser using Computer Use. If you need me to enable a setting or grant permission, guide me through it step by step.
> Let me finish showing you all my examples before you begin building. Preserve our existing project and do not incur additional expenses.

### Message 2: Creative director request (2026-12-10T13:59:51.225Z UTC)

> Act as my professional creative director and high-end website designer for Orbis.
>
> Study my platform, its purpose, target audience and capabilities. Independently decide what visual identity, typography, colors, imagery, layout and animations would best suit my business.
>
> I want a luxurious, sophisticated, welcoming and exceptionally modern homepage with a premium 2027 aesthetic.
>
> Use Claude Design and Taste Skill if available.
>
> Do not expect me to make every design decision. Use your own professional design judgment.
>
> Create two distinctive homepage hero concepts and show me visual previews before modifying my existing website.
>
> Avoid generic templates, oversized generation boxes, overcrowding and outdated designs.
>
> Preserve all existing functionality and do not incur additional expenses. /design

### Message 3: "Premium website design directive" (sent with the five reference images) (2026-12-10T14:07:28.906Z UTC)

> ORBIS — PREMIUM WEBSITE DESIGN DIRECTIVE
> 1. Your role
> I want you to act as an exceptionally talented, professional UI/UX designer, senior frontend developer, brand designer and high-end creative director.
> Use Frontend Design, Taste Skill, Claude Design and any other relevant professional design tools that are available and enabled in our session.
> Study Orbis, its purpose, capabilities, target audience and long-term objectives. Use your own professional design judgment to determine what would make our website exceptionally attractive, engaging and successful.
> I do not want to have to make every individual design decision myself.
> 2. Understand my five reference images
> Please carefully study all five uploaded images in their original upload order.
>
> * Image 1: Independent homepage design reference.
> * Image 2: Independent homepage design reference.
> * Image 3: Independent homepage design reference.
> * Image 4: Homepage design reference.
> * Image 5: Dashboard/workspace design belonging directly to the homepage shown in Image 4.
>
> The first three images are completely separate homepage references. They are not connected to each other.
> Images 4 and 5 belong together. They demonstrate how a homepage and its corresponding dashboard can share the same professional visual identity, branding, colors and design language.
> Do not confuse the fifth image with a homepage or export page.
> 3. Layout and structure — extremely important
> I want the layout, structure, organization, spacing, placement and proportions to remain very similar to the reference images.
> Do not unnecessarily rearrange everything or create a completely different layout.
> However, I want Orbis to have its own original:
>
> * Brand identity.
> * Color palette.
> * Typography.
> * Logo and branding.
> * Background visuals.
> * Icons and graphics.
> * Button styling.
> * Animations.
> * Creative visual details.
>
> Maintain the sophisticated structure of the references while making the actual appearance distinctive to Orbis.
> Do not directly copy another company's website, branding or proprietary assets.
> 4. Premium 2027 visual direction
> I want Orbis to look like a highly sophisticated, next-generation AI technology company.
> The website must feel:
>
> * Extremely premium and classy.
> * Rich and visually sophisticated.
> * Modern and forward-thinking.
> * Beautiful, engaging and welcoming.
> * Creative and memorable.
> * Clean, organized and professional.
> * Cinematic without becoming overcrowded.
> * Visually impressive without excessive decoration.
>
> I want a website that immediately makes visitors interested in exploring Orbis and creating their own 3D worlds.
> Do not make it look like an outdated website, generic template or ordinary AI-generated landing page.
> 5. Homepage hero section
> The homepage hero is one of the most important parts of the entire website.
> Pay extremely close attention to:
>
> * Elegant, sophisticated headline typography.
> * Beautiful text sizing and hierarchy.
> * Balanced visual proportions.
> * Premium background imagery.
> * Immersive 3D environmental visuals.
> * Carefully positioned navigation.
> * Attractive call-to-action buttons.
> * Subtle lighting and sophisticated animations.
> * Generous breathing room between elements.
> * A clear and compelling presentation of Orbis.
>
> The hero must be visually impressive while maintaining the cleanliness and organization of my uploaded references.
> Do not add unnecessary cards, excessive gradients, distracting glowing borders or oversized visual elements.
> 6. AI generation prompt box
> The generation prompt box must look exceptionally polished and professionally designed.
> I do not want it to be excessively wide, stretched, bulky or oversized.
> Make sure it has:
>
> * Balanced width and height.
> * Comfortable internal spacing.
> * Elegant borders and rounded corners.
> * Professionally sized text and icons.
> * Clearly organized text, image and video input options.
> * An attractive generation button.
> * A clean and intuitive user experience.
>
> The generation box must complement the homepage rather than overwhelm it.
> 7. Homepage and dashboard connection
> The homepage and dashboard must feel like they belong to the same premium platform.
> Study the relationship between Images 4 and 5 particularly carefully.
> Maintain a consistent visual identity across both pages, including:
>
> * Colors.
> * Typography.
> * Buttons.
> * Navigation.
> * Icons.
> * Backgrounds.
> * Spacing.
> * Interactive elements.
> * Overall professional atmosphere.
>
> The dashboard should feel like a sophisticated AI 3D creation workspace, with intuitive access to Orbis's generation, reconstruction, editing, exploration and export capabilities.
> 8. Design for Orbis specifically
> Remember that Orbis is an independent spatial-intelligence AI platform inspired by the capabilities of World Labs Marble and Atlas.
> Our target audience includes game developers, software developers, designers, 3D artists, filmmakers, architects and ordinary creative users.
> The website should communicate Orbis's intended capabilities, including:
>
> * Text-to-3D-world generation.
> * Image-to-3D-world generation.
> * Video-to-3D-world reconstruction.
> * Interactive world exploration.
> * AI world editing and expansion.
> * Game-ready environment creation.
> * 3D asset and environment exports.
>
> Only advertise capabilities as currently available when they have been genuinely implemented and verified. Clearly identify experimental or upcoming features.
> 9. Responsive website design
> Ensure the website looks beautiful and professional across desktop computers, laptops, tablets and mobile devices.
> Do not simply stretch or shrink the desktop design. Maintain proper proportions, readability, spacing and usability across different screen sizes.
> 10. Design previews and approval
> Before permanently changing our existing website:
>
> 1. Carefully analyze all five reference images.
> 2. Determine the most suitable creative direction for Orbis.
> 3. Produce two exceptionally polished homepage design concepts. Keep one closely aligned with the layout of Image 4 so its corresponding dashboard can follow the structure of Image 5.
> 4. Show me actual rendered browser previews or high-quality visual mockups.
> 5. Allow me to approve the preferred design.
> 6. Create the corresponding dashboard preview using the same approved visual identity.
> 7. Implement the approved designs after receiving my authorization.
>
> Use browser screenshots and visual inspection tools where available to evaluate your own work.
> Do not consider a design finished simply because the code runs. Evaluate its actual visual appearance, typography, proportions, spacing, alignment and overall professional quality.
> 11. Mandatory project rules
>
> * Preserve our existing Orbis architecture and development progress.
> * Do not restart the project.
> * Do not remove existing working features.
> * Do not unnecessarily modify the underlying AI engine while designing the website.
> * Use commercially permitted assets, fonts and libraries.
> * Do not incur additional expenses without my explicit authorization.
> * Do not fabricate customer statistics, reviews, partnerships or AI generation results.
> * Clearly distinguish design mockups from actual working functionality.
>
> Final objective
> I want Orbis to have an exceptionally beautiful, high-end, distinctive and welcoming website that visually competes with the professionalism of World Labs Marble and Atlas.
> Keep the layout and structure very similar to my references, but give Orbis its own original colors, branding, creative styling and premium visual identity.
> Please use your professional creative abilities to produce something truly impressive. I want a website that looks like it belongs among the leading AI technology platforms of 2027.
> Prioritize quality over rushing. Begin by studying my five uploaded images and preparing the visual design concepts for my approval.
>
> [Image `user_0001_line4039.webp`: in the handoff zip, `chat-history/user-attachments/`]
>
> [Image `user_0002_line4039.webp`: in the handoff zip, `chat-history/user-attachments/`]
>
> [Image `user_0003_line4039.webp`: in the handoff zip, `chat-history/user-attachments/`]
>
> [Image `user_0004_line4039.webp`: in the handoff zip, `chat-history/user-attachments/`]
>
> [Image `user_0005_line4039.webp`: in the handoff zip, `chat-history/user-attachments/`]

### Message 4: Round 2: bright, Grok Imagine layout (sent with the Grok Imagine screenshot; this is the current brief) (2026-12-10T14:51:41.886Z UTC)

> I want you to act as an exceptionally talented, high-end professional website designer, UI/UX specialist and creative director for Orbis.
>
> Carefully study all five reference images I previously uploaded, along with the Orbis design concepts you already created.
>
> REFERENCE DESIGN DIRECTION
>
> - Images 1–3 are independent website design references.
> - Image 4 is the Dovetail homepage.
> - Image 5 is the corresponding Dovetail dashboard.
> - Pay particular attention to the Grok Imagine reference, especially its clean organization, featured templates, discovery gallery and floating generation prompt box.
>
> Use Grok Imagine as the primary layout inspiration, but do not directly copy its website.
>
> VISUAL DESIGN REQUIREMENTS
>
> I want Orbis to look like an exceptionally premium, sophisticated, professionally designed 2027 website.
>
> The website must feel:
>
> - Cheerful, friendly and welcoming.
> - Luxurious, classy and sophisticated.
> - Creative, exciting and imaginative.
> - Exceptionally clean and organized.
> - Modern, immersive and visually impressive.
> - Playful without appearing childish.
>
> I do not want depressing black, brown or gray backgrounds, generic templates or outdated designs.
>
> Create a beautiful, immersive 3D-world atmosphere with rich, harmonious colors, dimensional scenery, attractive lighting and sophisticated visual effects. Use your professional judgment to select the perfect color palette for Orbis.
>
> HOMEPAGE STRUCTURE
>
> Create a similar level of organization and visual cleanliness to the Grok Imagine reference, including:
>
> - Elegant navigation with original Orbis branding.
> - A beautifully organized featured world templates section.
> - A Discover Worlds section displaying impressive 3D environments.
> - A compact, elegant floating generation prompt box.
> - Clearly organized Text, Photo and Video generation options.
> - An upload button and attractive Generate button.
> - Beautiful typography, consistent icons and perfectly balanced spacing.
> - Carefully positioned elements with sufficient breathing room.
>
> Every element must have a meaningful position. Nothing should appear crowded, randomly placed, excessively large or stretched.
>
> ORIGINAL BRAND IDENTITY
>
> Create our own distinctive colors, graphics, typography, icons, buttons, backgrounds and visual personality.
>
> I want the professional organization of the reference websites, but I want Orbis to have its own recognizable identity.
>
> The homepage and dashboard must complement one another and feel like parts of the same premium platform.
>
> PROFESSIONAL DESIGN EXECUTION
>
> Use Frontend Design, Taste Skill and any other available, authorized professional design tools.
>
> Do not expect me to make every creative decision. Study Orbis, understand what our platform does, and independently determine what would make it exceptionally attractive to our users.
>
> Create two genuinely different, high-fidelity homepage design concepts. Show me actual visual previews of both desktop and mobile layouts, not just written descriptions.
>
> Review the designs for visual balance, alignment, typography, readability, spacing, responsiveness and overall professional quality before presenting them.
>
> Do not implement the final design until I approve it. Preserve all existing functionality, architecture and development progress. Do not incur additional expenses without my authorization.
>
> I want the finished website to look like it was created by an exceptional, high-end professional design agency — not a generic AI website builder.
>
> [Image `user_0006_line4762.webp`: in the handoff zip, `chat-history/user-attachments/`]
