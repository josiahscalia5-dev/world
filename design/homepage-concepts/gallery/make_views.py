"""First views for the homepage gallery, made exactly as Orbis's text-to-world makes view 0:
plan = ScenePlanner(models).plan_text(prompt); models.get("text2image")(plan.keyframe_prompt, negative, seed, 512, 512)."""
import json, sys, time
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, "/home/user/world")
from orbis.config import Config
from orbis.orchestrator import Engine
from orbis.planner.scene_planner import ScenePlanner

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
PROMPTS = {
 "greenhouse-cafe": "a sunlit greenhouse cafe with hanging plants, white iron frames, pastel tiles and small marble tables",
 "treehouse": "a cozy treehouse bedroom with a round window, warm wood, fairy lights and a colorful patchwork quilt",
 "riad": "a moroccan riad courtyard with blue and white zellige tiles, a fountain and orange trees in sunlight",
 "tea-room": "a japanese tea room with tatami mats and open shoji doors facing a cherry blossom garden",
 "deco-lounge": "an art deco hotel lounge with emerald velvet sofas, brass lamps, a terrazzo floor and tall arched windows",
 "library": "a whimsical library with tall rainbow colored bookshelves, a spiral staircase and a big skylight",
 "ice-cream": "a pastel retro ice cream parlor with pink and mint counters, a checkered floor and big windows",
 "beach-house": "a bright beach house living room with white wood walls, rattan chairs, turquoise cushions and an ocean view",
 "alpine-cabin": "an alpine cabin living room with a stone fireplace, wool blankets and big windows facing snowy mountains",
 "art-studio": "a sunlit artist studio with tall windows, easels, colorful canvases, plants and a wooden floor",
 "space-lounge": "a bright observation lounge on a space station with white curved walls and a huge window facing a blue planet",
 "underwater": "an underwater glass dome lounge with white sofas and a colorful coral reef outside, turquoise light",
 "castle-hall": "a fairytale castle great hall with stained glass windows, long wooden tables and warm candle light",
 "toy-workshop": "a whimsical toy workshop with wooden toys, colorful shelves, workbenches and warm afternoon light",
 "pottery": "a bright pottery studio with shelves of colorful ceramics, a pottery wheel and green plants",
 "lake-sauna": "a scandinavian sauna lounge with pale wood and a large window facing a calm lake and pine forest",
 "garden-bath": "a luxurious bathroom with a freestanding tub, terracotta tiles, palm plants and soft daylight",
 "bakery": "a pastel french bakery with pink walls and glass cases full of macarons and pastries, golden light",
 "music-room": "a cozy music room with a grand piano, velvet curtains, warm lamps and a big window at sunset",
 "playroom": "a cheerful kids playroom with a climbing wall, colorful rugs, toys and big sunny windows",
}
SEEDS = [7, 21]
eng = Engine(Config())
s = eng.cfg.settings
planner = ScenePlanner(eng.models)
t2i = eng.models.get("text2image")
log = []
for name, prompt in PROMPTS.items():
    plan = planner.plan_text(prompt)
    for seed in SEEDS:
        t = time.time()
        img = t2i(plan.keyframe_prompt, negative=s.negative_prompt, seed=seed, width=512, height=512)
        Image.fromarray(np.asarray(img)).save(OUT / f"{name}_s{seed}.png")
        log.append({"name": name, "prompt": prompt, "keyframe_prompt": plan.keyframe_prompt, "scene_type": plan.scene_type,
                    "seed": seed, "seconds": round(time.time() - t, 1)})
        print(name, seed, plan.scene_type, log[-1]["seconds"], flush=True)
(OUT / "views.json").write_text(json.dumps({"negative": s.negative_prompt, "views": log}, indent=1))
print("done", flush=True)
