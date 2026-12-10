"""Orbis: a modular spatial-intelligence world generation engine.

Conventions (see docs/ARCHITECTURE.md):
  * Cameras use the OpenCV convention: x right, y down, z forward. ``c2w`` is a 4x4
    camera-to-world matrix and ``K`` is the 3x3 pixel intrinsics matrix.
  * The world frame is the OpenCV frame of the first camera (so world "up" is -Y).
    Exporters convert to Y-up (glTF / game engines) at write time.
  * Units are metres when the geometry backend is metric (MoGe-2 is). Otherwise they are
    arbitrary but consistent.
"""

__version__ = "0.1.0"
