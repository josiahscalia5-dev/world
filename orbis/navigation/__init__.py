"""Walkable navigation grid for generated worlds: floor detection, clearance, agent radius, regions,
spawn point and A* paths. numpy only; see ``DUET_CHANGES.md`` (section 3)."""

from .navgrid import NavGrid, build_navgrid, estimate_up

__all__ = ["NavGrid", "build_navgrid", "estimate_up"]
