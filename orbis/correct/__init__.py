"""Intelligent geometry corrections (Claude Duet, Precision AI).

Each correction fixes one kind of issue that ``orbis.inspect.mesh_findings`` reports, on plain mesh arrays,
and says what it changed. ``correct_world`` applies the ones an inspection asks for and saves the result
beside the original (``mesh_corrected.npz``); the original mesh is never overwritten.
"""

from .mesh import (apply_rotation, correct_mesh, correct_world, fill_small_holes, level_rotation,
                   remove_degenerate, remove_floaters, remove_streaks)

__all__ = ["apply_rotation", "correct_mesh", "correct_world", "fill_small_holes", "level_rotation",
           "remove_degenerate", "remove_floaters", "remove_streaks"]
