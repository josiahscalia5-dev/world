"""Scene planner: decides *what* to build and *where to look next*.

The default planner is deterministic and explainable (lexicon + perception + spatial
memory). It exposes one interface so an LLM planner (e.g. a local Apache-2.0 Qwen2.5)
can replace prompt analysis later without touching the pipelines.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field

import numpy as np

from ..camera import Camera, yaw_pitch_pose

INTERIOR_WORDS = {
    "room", "bedroom", "kitchen", "bathroom", "living", "office", "interior", "indoor", "inside", "hall", "hallway",
    "corridor", "library", "cafe", "restaurant", "bar", "classroom", "studio", "loft", "attic", "basement", "lobby",
    "museum", "gallery", "church", "cathedral", "temple", "warehouse", "garage", "shop", "store", "apartment",
    "cabin", "workshop", "laboratory", "lab", "dungeon", "cave", "spaceship", "throne", "chamber", "gym", "theater",
}
EXTERIOR_WORDS = {
    "forest", "street", "city", "mountain", "mountains", "beach", "desert", "garden", "landscape", "outdoor",
    "outside", "village", "park", "field", "valley", "river", "lake", "ocean", "sea", "island", "canyon", "jungle",
    "meadow", "town", "plaza", "square", "harbor", "port", "snow", "skyline", "rooftop", "ruins", "countryside",
    "highway", "road", "alley", "courtyard", "cliff", "waterfall", "volcano", "planet", "farm", "campsite",
}
STYLE_SUFFIX = "highly detailed, photorealistic, natural lighting, wide angle, 8k"
# words that tie a prompt attribute to the surface a steep view looks at (direction_prompt)
SURFACE_WORDS = {
    "floor": {"floor", "floors", "flooring", "floorboards", "parquet", "rug", "rugs", "carpet", "carpets", "carpeted",
              "tile", "tiles", "tiled", "mat", "mats", "marble", "terrazzo", "linoleum"},
    "ceiling": {"ceiling", "ceilings", "beam", "beams", "rafters", "vaulted", "chandelier", "chandeliers", "skylight",
                "skylights", "dome", "pendant", "coffered", "stucco"},
    "ground": {"ground", "grass", "grassy", "lawn", "sand", "sandy", "path", "paths", "road", "roads", "pavement",
               "cobblestone", "cobblestones", "gravel", "dirt", "moss", "mossy", "snow", "snowy", "water", "mud",
               "stones", "rocks", "leaves", "street", "streets", "puddles", "trail"},
    "sky": {"sky", "skies", "cloud", "clouds", "cloudy", "sunset", "sunrise", "dusk", "dawn", "stars", "starry", "moon",
            "sun", "aurora", "overcast", "fog", "mist"},
}


@dataclass
class ScenePlan:
    prompt: str
    scene_type: str  # interior | exterior
    reasons: list = field(default_factory=list)
    keyframe_prompt: str = ""
    negative_prompt: str = ""
    expansion_steps: int = 6
    candidate_yaws: list = field(default_factory=list)
    candidate_pitches: list = field(default_factory=list)
    translation: float = 0.0  # metres the camera may move from the origin (exteriors)
    seed: int = 0

    def to_dict(self):
        return asdict(self)


class ScenePlanner:
    def __init__(self, models=None):
        self.models = models

    def classify_text(self, prompt: str) -> tuple[str | None, list[str]]:
        words = set(re.findall(r"[a-z]+", prompt.lower()))
        i, e = words & INTERIOR_WORDS, words & EXTERIOR_WORDS
        if len(i) > len(e):
            return "interior", [f"interior keywords: {sorted(i)}"]
        if len(e) > len(i):
            return "exterior", [f"exterior keywords: {sorted(e)}"]
        return None, ["no decisive keywords"]

    def classify_image(self, image: np.ndarray, sky_frac: float | None = None) -> tuple[str, list[str]]:
        reasons = []
        votes = 0.0
        if sky_frac is not None:
            reasons.append(f"sky/infinite-depth fraction {sky_frac:.3f}")
            votes += 1.0 if sky_frac > 0.04 else -0.5
        if self.models is not None:
            try:
                p = self.models.get("score")([image], ["a photo of an indoor room interior", "a photo of an outdoor scene"])[0]
                reasons.append(f"SigLIP indoor={p[0]:.3f} outdoor={p[1]:.3f}")
                votes += 1.0 if p[1] > p[0] else -1.0
            except Exception as ex:  # scorer optional
                reasons.append(f"scorer unavailable: {ex}")
        return ("exterior" if votes > 0 else "interior"), reasons

    def plan_text(self, prompt: str, steps: int | None = None, seed: int = 0) -> ScenePlan:
        st, reasons = self.classify_text(prompt)
        st = st or "interior"
        return self._plan(prompt, st, reasons, steps, seed)

    def plan_image(self, image: np.ndarray, prompt: str = "", sky_frac: float | None = None,
                   steps: int | None = None, seed: int = 0) -> ScenePlan:
        st, reasons = self.classify_text(prompt) if prompt else (None, [])
        if st is None:
            st, r2 = self.classify_image(image, sky_frac)
            reasons += r2
        return self._plan(prompt, st, reasons, steps, seed)

    def _plan(self, prompt, st, reasons, steps, seed) -> ScenePlan:
        if st == "interior":
            yaws = [-45, 45, -90, 90, -135, 135, 180]
            pitches = [0, 35, -35]
            n = 6 if steps is None else steps
            trans = 0.0
        else:
            yaws = [-40, 40, -80, 80, -120, 120, 180]
            pitches = [0, -20]
            n = 4 if steps is None else steps
            trans = 0.0
        kp = f"{prompt}, {STYLE_SUFFIX}" if prompt else ""
        return ScenePlan(prompt, st, reasons, kp, "", n, yaws, pitches, trans, seed)

    # --- next-best-view over spatial memory ------------------------------------------
    @staticmethod
    def fov_grid(base: Camera, scene_type: str, overlap: float = 0.45):
        """Candidate yaw/pitch angles spaced so neighbouring views overlap by ~`overlap`."""
        ys = max(10.0, (1 - overlap) * base.fov_x)
        ps = max(10.0, (1 - overlap) * base.fov_y)
        yaws = sorted({int(round(k * ys)) for k in range(-int(180 // ys), int(180 // ys) + 1)} | {180})
        max_pitch = 70 if scene_type == "interior" else 35
        pitches = [0] + [int(round(k * ps)) for k in range(1, int(max_pitch // ps) + 1)]
        pitches += [-p for p in pitches[1:]]
        return yaws, pitches

    def candidates(self, plan: ScenePlan, base: Camera, used: set) -> list[tuple[str, Camera]]:
        out = []
        yaws, pitches = self.fov_grid(base, plan.scene_type)
        plan.candidate_yaws, plan.candidate_pitches = yaws, pitches
        for p in pitches:
            for y in yaws:
                key = f"yaw{y}_pitch{p}"
                if key in used or (y == 0 and p == 0):
                    continue
                out.append((key, base.with_pose(base.c2w @ yaw_pitch_pose([0, 0, 0], y, p))))
        return out

    def next_view(self, plan: ScenePlan, memory, base: Camera, used: set, min_overlap: float = 0.25):
        cands = self.candidates(plan, base, used)
        if not cands:
            return None, None, []
        idx, scores = memory.next_best_view([c for _, c in cands], min_overlap=min_overlap)
        table = [{"key": k, **s} for (k, _), s in zip(cands, scores)]
        if idx < 0:
            return None, None, table
        return cands[idx][0], cands[idx][1], table

    # --- coverage planning (complete worlds) -------------------------------------------
    @staticmethod
    def coverage_schedule(scene_type: str, fov_x: float, fov_y: float, overlap: float = 0.45) -> list[tuple]:
        """Ordered (phase, key, yaw, pitch) views that tile the whole sphere around the origin.

        Order matters for consistency: every view is adjacent to already-built content, the
        horizontal ring grows alternately left/right from the keyframe (no one-sided worlds),
        then the floor/ground ring, the ceiling/sky ring, and finally the two poles.
        """
        def ring(pitch: float, phase: str):
            step = (1 - overlap) * fov_x / max(math.cos(math.radians(abs(pitch))), 0.2)
            n = max(3, int(math.ceil(360.0 / step)))
            yaws = [k * 360.0 / n for k in range(n)]
            yaws = [y if y <= 180 else y - 360 for y in yaws]
            order = sorted(yaws, key=lambda y: (abs(y), -y))  # 0, +s, -s, +2s, -2s, ..., 180
            return [(phase, f"yaw{int(round(y))}_pitch{int(round(pitch))}", float(y), float(pitch)) for y in order]

        elev = min(45.0, (1 - overlap) * fov_y)  # ring elevation keeps ~overlap with the horizon ring
        sched = ring(0.0, "ring")
        down, up = ring(-elev, "floor" if scene_type == "interior" else "ground"), ring(elev, "ceiling" if scene_type == "interior" else "sky")
        nadir = [("floor" if scene_type == "interior" else "ground", "yaw0_pitch-90", 0.0, -90.0)]
        zenith = [("ceiling" if scene_type == "interior" else "sky", "yaw0_pitch90", 0.0, 90.0)]
        sched += down + nadir + up + zenith
        return sched

    @staticmethod
    def walk_positions(memory, base: Camera, scale: float, radii=(0.3, 0.55), n_dir: int = 8,
                       clearance: float | None = None, max_radius: float = 2.0) -> list[np.ndarray]:
        """Camera centres inside carved free space around the origin (for walk-in views that
        fill disocclusions). Uses spatial memory: FREE cell and no occupied cell nearby."""
        from ..memory.spatial_memory import FREE
        clearance = clearance or max(0.15, 0.06 * scale)
        R = base.c2w[:3, :3]
        out = []
        for rf in radii:
            r = min(max_radius, rf * scale)
            for k in range(n_dir):
                a = 2 * math.pi * k / n_dir
                p = base.center + R @ np.array([math.sin(a) * r, 0.0, math.cos(a) * r])
                if memory.state(p[None])[0] != FREE:
                    continue
                if memory.check_path([base.with_pose(np.block([[np.eye(3), p[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]]))],
                                     radius=clearance):
                    continue
                out.append(p)
        return out

    @staticmethod
    def direction_prompt(prompt: str, scene_type: str, pitch: float, min_pitch: float = 30.0) -> str | None:
        """Inpainting prompt for a steep view (|pitch| >= min_pitch), or None to keep the full prompt.

        A floor view prompted with the whole room ("... a sofa, wooden floor and large windows")
        makes the inpainter paint a complete room, windows included, into the floor. Keep only the
        attributes about the surface the view looks at, and name that surface explicitly.
        """
        if abs(pitch) < min_pitch:
            return None
        down = pitch < 0
        surface = ("floor" if down else "ceiling") if scene_type == "interior" else ("ground" if down else "sky")
        text = prompt.strip().rstrip(".")
        m = re.search(r"\s+with\s+", text)
        head, rest = (text[:m.start()], text[m.end():]) if m else (text, "")
        clauses = [c.strip() for c in head.split(",")]
        base, attrs = clauses[0], clauses[1:] + re.split(r",|\s+and\s+", rest)
        words = SURFACE_WORDS[surface]
        keep = [a.strip() for a in attrs if a.strip() and set(re.findall(r"[a-z]+", a.lower())) & words]
        lead = ", ".join(keep) if keep else f"the {surface}"
        look = f"looking {'down' if down else 'up'} at the {surface}"
        where = f"sky above {base}" if surface == "sky" else f"{surface} of {base}"
        return f"{lead}, {look}, {where}, {STYLE_SUFFIX}"

    @staticmethod
    def direction_hint(key: str, scene_type: str) -> str:
        m = re.search(r"yaw(-?\d+)_pitch(-?\d+)", key)
        y, p = (int(m.group(1)), int(m.group(2))) if m else (0, 0)
        if p > 20:
            return "ceiling" if scene_type == "interior" else "sky"
        if p < -20:
            return "floor" if scene_type == "interior" else "ground"
        return ""
