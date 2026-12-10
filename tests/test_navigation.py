"""Navigation grid on synthetic rooms (OpenCV world frame: x right, y down, z forward; up is -Y)."""

import json

import numpy as np
import pytest

from orbis.navigation import NavGrid, build_navgrid, estimate_up

FLOOR_Y, CEIL_Y = 1.5, -1.0  # floor 1.5 m below the first camera, ceiling 2.5 m above the floor


class MeshBuilder:
    def __init__(self):
        self.v, self.f = [], []

    def quad(self, p0, du, dv, n=1):
        """A subdivided parallelogram p0 + a*du + b*dv, a, b in [0, 1]."""
        base = len(self.v)
        p0, du, dv = map(np.asarray, (p0, du, dv))
        for a in range(n + 1):
            for b in range(n + 1):
                self.v.append(p0 + du * a / n + dv * b / n)
        for a in range(n):
            for b in range(n):
                k = base + a * (n + 1) + b
                self.f += [[k, k + n + 1, k + 1], [k + 1, k + n + 1, k + n + 2]]
        return self

    def box(self, lo, hi):
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        dx, dy, dz = np.diag(hi - lo)
        for p0, du, dv in [(lo, dx, dz), (lo + dy, dx, dz), (lo, dx, dy), (lo + dz, dx, dy), (lo, dy, dz),
                           (lo + dx, dy, dz)]:
            self.quad(p0, du, dv, 4)
        return self

    def arrays(self):
        return np.array(self.v, float), np.array(self.f, np.int64)


def room(divider=True, door=True, table=True, stray=True):
    m = MeshBuilder()
    m.quad((-3, FLOOR_Y, -3), (6, 0, 0), (0, 0, 6), 30)        # floor
    m.quad((-3, CEIL_Y, -3), (6, 0, 0), (0, 0, 6), 30)         # ceiling
    h = (0, FLOOR_Y - CEIL_Y, 0)
    for p0, d in [((-3, CEIL_Y, -3), (6, 0, 0)), ((-3, CEIL_Y, 3), (6, 0, 0)),
                  ((-3, CEIL_Y, -3), (0, 0, 6)), ((3, CEIL_Y, -3), (0, 0, 6))]:
        m.quad(p0, d, h, 20)                                    # outer walls
    if divider:  # wall across z = 1 with an optional 1.2 m door at x in [-0.6, 0.6]
        if door:
            m.box((-3, CEIL_Y, 0.95), (-0.6, FLOOR_Y, 1.05)).box((0.6, CEIL_Y, 0.95), (3, FLOOR_Y, 1.05))
        else:
            m.box((-3, CEIL_Y, 0.95), (3, FLOOR_Y, 1.05))
    if table:  # 0.75 m high table at x in [1, 2], z in [-2, -1]
        m.box((1, FLOOR_Y - 0.75, -2), (2, FLOOR_Y - 0.72, -1))
    if stray:  # a small fragment floating 1 m below the floor
        m.quad((-1, FLOOR_Y + 1.0, -1), (0.12, 0, 0), (0, 0, 0.12), 1)
    return m.arrays()


@pytest.fixture(scope="module")
def grid():
    v, f = room()
    return build_navgrid(v, f, up=(0, -1, 0))


def test_estimate_up_recovers_tilt():
    v, f = room()
    ang = np.radians(10)
    R = np.array([[1, 0, 0], [0, np.cos(ang), -np.sin(ang)], [0, np.sin(ang), np.cos(ang)]])
    up = estimate_up(v @ R.T, f)
    assert np.degrees(np.arccos(np.clip(up @ (R @ [0, -1, 0]), -1, 1))) < 1.0


def test_floor_spawn_and_area(grid):
    st = grid.stats()
    assert st["spawn"] is not None and grid.region[tuple(st["spawn"])] == 0
    assert np.nanmax(grid.floor) < -FLOOR_Y + 1.0  # the top of the ceiling is never a floor
    spawn = grid.point_of(*grid.spawn)
    assert abs(spawn[1] - FLOOR_Y) < 0.05 and abs(spawn[0]) < 0.3 and abs(spawn[2]) < 0.3
    # 36 m2 room minus walls, divider, table and a 0.25 m margin: clearly most of it, clearly not all
    assert 18 < st["main_region_area_m2"] < 30


def test_stray_fragment_below_floor_is_ignored(grid):
    i, j = grid.cell_of((-0.95, FLOOR_Y, -0.95))
    assert abs(grid.floor[i, j] - (-FLOOR_Y)) < 0.05 and grid.walkable[i, j]


def test_table_and_walls_block(grid):
    under = grid.cell_of((1.5, FLOOR_Y, -1.5))  # under the table: no head room, so only the table top is there,
    assert grid.region[under] != 0                # and it is not reachable from the floor
    assert not grid.walkable[grid.cell_of((2.0, FLOOR_Y, 1.0))]    # inside the divider
    assert not grid.walkable[grid.cell_of((2.9, FLOOR_Y, 0.0))]    # within agent radius of the outer wall


def test_path_goes_through_the_door(grid):
    a, b = (2.0, FLOOR_Y, 0.0), (2.0, FLOOR_Y, 2.2)
    p = grid.find_path(a, b)
    assert p is not None and len(p) >= 3
    xs = [q[0] for q in p]
    assert min(xs) < 0.6  # had to detour to the door at |x| < 0.6
    for q0, q1 in zip(p, p[1:]):  # every straight segment of the smoothed path stays walkable
        for t in np.linspace(0, 1, 20):
            assert grid.walkable[grid.cell_of(q0 + (q1 - q0) * t)]
    length = sum(np.linalg.norm(q1 - q0) for q0, q1 in zip(p, p[1:]))
    assert 2.2 < length < 6.0


def test_closed_door_splits_regions():
    v, f = room(door=False)
    g = build_navgrid(v, f, up=(0, -1, 0))
    assert g.region[g.cell_of((2.0, FLOOR_Y, 0.0))] != g.region[g.cell_of((2.0, FLOOR_Y, 2.2))]
    assert g.find_path((2.0, FLOOR_Y, 0.0), (2.0, FLOOR_Y, 2.2)) is None


def test_step_height_separates_a_ledge():
    m = MeshBuilder().quad((-2, FLOOR_Y, -2), (4, 0, 0), (0, 0, 2), 20)
    m.quad((-2, FLOOR_Y - 0.6, 0), (4, 0, 0), (0, 0, 2), 20)  # a 0.6 m ledge, too high to step
    v, f = m.arrays()
    g = build_navgrid(v, f, up=(0, -1, 0), agent_radius=0.0, spawn_near=(0, 0, -1))
    assert g.stats()["regions"] == 2 and g.region[g.cell_of((0, FLOOR_Y, -1))] == 0
    g2 = build_navgrid(v, f, up=(0, -1, 0), agent_radius=0.0, step_height=0.7, agent_height=0.5)
    assert g2.stats()["regions"] == 1


def test_sky_faces_are_ignored():
    v, f = room(divider=False, table=False, stray=False)
    labels = np.full(len(f), -1)
    labels[: 2 * 30 * 30] = 1  # label the floor as sky: nothing is left to stand on
    g = build_navgrid(v, f, face_label=labels, up=(0, -1, 0))
    assert g.stats()["walkable_cells"] == 0 and g.spawn is None
    assert g.find_path((0, FLOOR_Y, 0), (1, FLOOR_Y, 1)) is None


def test_save_load_and_cli(grid, tmp_path):
    grid.save(tmp_path / "nav.json")
    g2 = NavGrid.load(tmp_path / "nav.json")
    assert np.array_equal(g2.walkable, grid.walkable) and g2.spawn == grid.spawn
    d = json.loads((tmp_path / "nav.json").read_text())
    assert d["spawn_gltf"][1] == pytest.approx(-d["spawn_world"][1])
    from orbis.navigation.__main__ import main
    v, f = room()
    np.savez(tmp_path / "mesh.npz", verts=v.astype(np.float32), faces=f, face_label=np.full(len(f), -1, np.int16))
    assert main([str(tmp_path), "--path", "2", "1.5", "0", "2", "1.5", "2.2"]) == 0
    assert (tmp_path / "navgrid.json").is_file()
