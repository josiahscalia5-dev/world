"""Collect the real Orbis pictures used by the round-3 homepage concepts into round-3/media and write worlds.json.

Nothing here is generated or retouched for the website. Every picture is one of:
- a first view made by the real text-to-world keyframe step (gallery/make_views.py, 512x512, Dreamshaper-8 LCM on CPU);
- a render of the real living-room world from session 3 (round-1/assets, made by round-1/tools/make_assets.py).
Only copies and JPEG re-encodes happen here; colour statistics are measured for card tints.

usage: .venv/Scripts/python.exe -I design/homepage-concepts/round-3/tools/make_media.py
"""
import colorsys
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

ROUND = Path(__file__).resolve().parent.parent
CONCEPTS = ROUND.parent
GALLERY = CONCEPTS / "gallery"
MEDIA = ROUND / "media"

# (gallery name, seed, display name, object-position for wide or tall crops, primary pick)
PICKS = [
    ("greenhouse-cafe", 7, "Greenhouse café", "50% 60%", True),
    ("greenhouse-cafe", 21, "Greenhouse café", "50% 55%", False),
    ("riad", 21, "Riad courtyard", "50% 68%", True),
    ("riad", 7, "Riad courtyard", "50% 55%", False),
    ("ice-cream", 21, "Ice cream parlor", "50% 60%", True),
    ("ice-cream", 7, "Ice cream parlor", "50% 55%", False),
    ("beach-house", 7, "Beach house", "55% 60%", True),
    ("beach-house", 21, "Beach house", "60% 55%", False),
    ("bakery", 7, "Pink bakery", "50% 55%", True),
    ("bakery", 21, "Pink bakery", "50% 60%", False),
    ("playroom", 21, "Sunny playroom", "45% 60%", True),
    ("playroom", 7, "Sunny playroom", "40% 55%", False),
    ("space-lounge", 7, "Space lounge", "62% 60%", True),
    ("underwater", 7, "Underwater lounge", "50% 68%", True),
    ("tea-room", 21, "Tea room in blossom", "40% 45%", True),
    ("art-studio", 7, "Art studio", "55% 50%", True),
    ("deco-lounge", 7, "Emerald lounge", "50% 62%", True),
    ("alpine-cabin", 21, "Alpine cabin", "45% 45%", True),
]

PROOF = [
    # (source, id, what it is, honest caption)
    (CONCEPTS / "round-1" / "assets" / "room-walk.jpg", "proof-walk-in",
     "A new camera position inside a real generated world (the session-3 living room), rendered from its Gaussian splats",
     "Rendered from inside a world Orbis built from one sentence: the camera has walked into the room."),
    (CONCEPTS / "round-1" / "assets" / "room-wide-clay.jpg", "proof-clay-mesh",
     "The same world's fused mesh, rendered without color (clay)",
     "The world's mesh without color: real geometry you can export as GLB with a collider."),
    (CONCEPTS / "round-1" / "assets" / "orb-poster.jpg", "proof-orbit-still",
     "A still from an orbit around the same real world",
     "A still from a camera orbit inside a generated world."),
]


def colour_stats(im):
    small = np.asarray(im.convert("RGB").resize((64, 64), Image.BILINEAR), dtype=np.float32) / 255.0
    px = small.reshape(-1, 3)
    mean = px.mean(0)
    lum = float((0.2126 * px[:, 0] + 0.7152 * px[:, 1] + 0.0722 * px[:, 2]).mean())
    # most colourful of the main colours: quantize to 6 colours, keep those covering >= 8 %,
    # pick the one with the highest saturation x value
    q = im.convert("RGB").resize((96, 96), Image.BILINEAR).quantize(colors=6, method=Image.Quantize.MEDIANCUT)
    pal = np.array(q.getpalette()[:18], dtype=np.float32).reshape(6, 3) / 255.0
    counts = np.bincount(np.asarray(q).ravel(), minlength=6) / (96 * 96)
    best, best_score = pal[int(np.argmax(counts))], -1.0
    for c, share in zip(pal, counts):
        if share < 0.08:
            continue
        h, s, v = colorsys.rgb_to_hsv(*c)
        if s * v > best_score:
            best, best_score = c, s * v
    to255 = lambda c: [int(round(x * 255)) for x in c]
    m, a = to255(mean), to255(best)
    return {"tint": f"{m[0]} {m[1]} {m[2]}", "accent": "#%02x%02x%02x" % tuple(a), "luminance": round(lum, 3)}


def main():
    MEDIA.mkdir(parents=True, exist_ok=True)
    meta = json.loads((GALLERY / "views.json").read_text(encoding="utf-8"))
    by_key = {(v["name"], v["seed"]): v for v in meta["views"]}
    worlds = []
    for name, seed, label, focus, primary in PICKS:
        v = by_key[(name, seed)]
        src = GALLERY / "views" / f"{name}_s{seed}.jpg"
        out = MEDIA / f"{name}-s{seed}.jpg"
        im = Image.open(src)
        im.convert("RGB").save(out, quality=88, optimize=True, progressive=True)
        exterior = v["scene_type"] != "interior"
        worlds.append({
            "id": f"{name}-s{seed}",
            "name": label,
            "file": f"media/{out.name}",
            "width": im.width, "height": im.height,
            "prompt": v["prompt"],
            "seed": seed,
            "seconds": v["seconds"],
            "scene_type": v["scene_type"],
            "status": "Outdoor (Preview)" if exterior else "Available",
            "focus": focus,
            "primary": primary,
            "kind": "first view",
            "caption": "The first view Orbis made from this prompt, on an ordinary 4-core computer",
            **colour_stats(im),
        })
    proof = []
    for src, pid, what, caption in PROOF:
        out = MEDIA / f"{pid}.jpg"
        shutil.copyfile(src, out)
        im = Image.open(out)
        proof.append({"id": pid, "file": f"media/{out.name}", "width": im.width, "height": im.height,
                      "what": what, "caption": caption, **colour_stats(im)})
    doc = {
        "about": "Real Orbis output only. 'worlds' are first views from the text-to-world keyframe step (the picture a "
                 "world grows from, not a finished 3D world); label them that way. 'proof' items are renders of one "
                 "real generated world (session 3, run B). Interiors are available; exteriors are a preview.",
        "worlds": worlds,
        "proof": proof,
    }
    (MEDIA / "worlds.json").write_text(json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{len(worlds)} first views and {len(proof)} proof renders written to {MEDIA}")
    for w in worlds:
        print(f"  {w['id']:<22} {w['status']:<18} lum {w['luminance']:.2f} tint {w['tint']:<12} accent {w['accent']}")


if __name__ == "__main__":
    main()
