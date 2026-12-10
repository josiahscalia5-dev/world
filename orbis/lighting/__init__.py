"""Lighting estimation for generated worlds.

Reads a world's 360° equirectangular panorama (``export/panorama.png``), estimates the lighting it shows
(9-coefficient spherical-harmonic irradiance, ambient colour, and a dominant key light such as the sun or a
window) and writes it as ``lighting.json`` and as a real ``KHR_lights_punctual`` light in a copy of the GLB.
numpy + Pillow only; see ``DUET_CHANGES.md`` (section 2).
"""

from .estimate import LightingEstimate, estimate_lighting, sh9_irradiance_at
from .gltf import add_light_to_glb, read_glb

__all__ = ["LightingEstimate", "estimate_lighting", "sh9_irradiance_at", "add_light_to_glb", "read_glb"]
