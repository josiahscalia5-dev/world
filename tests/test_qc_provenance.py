"""Splat provenance: every surface splat of a generated world is lifted from one saved view, so it
must lie on that view's depth map. The pre-patch truncation rollback broke this (STATUS 5.5)."""

import numpy as np

from orbis.camera import Camera
from orbis.pipelines import core
from orbis.qc import metrics
from orbis.world import World


def _world():
    world = World()
    cam = Camera.from_fov(60.0, 32, 24)
    y, x = np.mgrid[:24, :32]
    depth = (2.0 + 0.02 * x).astype(np.float32)  # a slanted wall
    image = np.full((24, 32, 3), 128, np.uint8)
    core.lift_view(world, image, cam, depth, np.ones((24, 32), bool), None, "source", "", core.Settings())
    return world


def test_lifted_splats_are_all_consistent():
    p = metrics.splat_provenance(_world())
    assert p["surface_splats"] > 0 and p["inconsistent"] == 0 and p["orphans"] == 0


def test_misplaced_and_orphan_splats_are_counted():
    world = _world()
    g = world.gaussians
    surf = np.nonzero(g.label == -1)[0]
    g.means[surf[:5]] += np.array([0.0, 0.0, 0.4], np.float32)  # 5 splats no longer on their view's depth
    g.view_id[surf[5:8]] = 99  # 3 splats from a view that is not in the world
    p = metrics.splat_provenance(world)
    assert p["inconsistent"] == 5 and p["orphans"] == 3
    assert p["inconsistent_frac"] == round(5 / p["surface_splats"], 6)
    assert p["per_view"] == {0: 5}


def test_generated_worlds_report_provenance_in_qc():
    rep = metrics.evaluate(_world())
    assert rep["provenance"]["inconsistent"] == 0
