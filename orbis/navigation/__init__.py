"""Walkable navigation grid for generated worlds: floor detection, clearance, agent radius, regions,
spawn point and A* paths. numpy only; see ``docs/NAVIGATION.md``."""

from .navgrid import NavGrid, build_navgrid, estimate_up

__all__ = ["NavGrid", "build_navgrid", "estimate_up"]
