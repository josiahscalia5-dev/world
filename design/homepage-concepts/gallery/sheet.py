import json, sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
V = Path(sys.argv[1]); out = sys.argv[2]
meta = json.loads((V / "views.json").read_text())["views"]
names = []
for m in meta:
    if m["name"] not in names: names.append(m["name"])
T = 230; cols = 8
rows = (len(meta) + cols - 1) // cols
sheet = Image.new("RGB", (cols * (T + 6) + 6, rows * (T + 26) + 6), (240, 240, 240))
d = ImageDraw.Draw(sheet)
try: font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 13)
except Exception: font = ImageFont.load_default()
for k, m in enumerate(meta):
    im = Image.open(V / f"{m['name']}_s{m['seed']}.png").convert("RGB").resize((T, T), Image.LANCZOS)
    x, y = 6 + (k % cols) * (T + 6), 6 + (k // cols) * (T + 26)
    sheet.paste(im, (x, y))
    d.text((x + 2, y + T + 4), f"{m['name']} s{m['seed']}" + (" EXT" if m["scene_type"] != "interior" else ""), fill=(20, 20, 20), font=font)
sheet.save(out, quality=88)
print(sheet.size)
