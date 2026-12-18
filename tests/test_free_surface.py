"""alpha-shape による自由表面判定のテスト(実装より先に書いた)。"""
import numpy as np
import pytest
import scipy.io
from conftest import DATABASE, requires_database
from tool.freeSurface import detect_free_surface, off_wall, tank_walls

NO_WALL = ()


def grid(nx, ny, dx=1.0, dy=1.0, x0=0.0, y0=0.0):
    x, y = np.meshgrid(x0 + dx * np.arange(nx), y0 + dy * np.arange(ny))
    return x.ravel(), y.ravel()


def test_rectangle_picks_only_the_outer_ring():
    x, y = grid(20, 30)
    free, isolated = detect_free_surface(x, y, 1.3, NO_WALL, 0.0)
    ring = (x == 0) | (x == 19) | (y == 0) | (y == 29)
    assert np.array_equal(free, ring)
    assert not isolated.any()


def test_random_points_in_a_disc_have_the_rim_as_surface():
    rng = np.random.default_rng(0)
    r, th = np.sqrt(rng.random(6000)), 2 * np.pi * rng.random(6000)
    x, y = r * np.cos(th), r * np.sin(th)
    free, _ = detect_free_surface(x, y, 0.08, NO_WALL, 0.0)
    assert free.sum() > 30
    assert np.median(np.hypot(x[free], y[free])) > 0.95


def _with_hole(radius):
    x, y = grid(61, 61)
    keep = np.hypot(x - 30, y - 30) > radius
    return x[keep], y[keep]


def test_hole_larger_than_alpha_has_an_inner_boundary():
    x, y = _with_hole(6.0)
    free, _ = detect_free_surface(x, y, 1.3, NO_WALL, 0.0)
    assert (free & (np.hypot(x - 30, y - 30) < 8)).sum() > 10


def test_hole_smaller_than_alpha_is_filled():
    x, y = _with_hole(1.1)
    free, _ = detect_free_surface(x, y, 3.0, NO_WALL, 0.0)
    assert (free & (np.hypot(x - 30, y - 30) < 10)).sum() == 0


def test_two_separate_blocks_each_have_their_own_boundary():
    xa, ya = grid(10, 10)
    xb, yb = grid(10, 10, x0=30.0)
    x, y = np.r_[xa, xb], np.r_[ya, yb]
    free, _ = detect_free_surface(x, y, 1.3, NO_WALL, 0.0)
    assert free[:100].sum() == 36 and free[100:].sum() == 36


def test_stretched_grid_stays_solid_when_alpha_exceeds_the_stretch():
    x, y = grid(20, 30, dx=3.0)
    free, _ = detect_free_surface(x, y, 2.5, NO_WALL, 0.0)
    assert np.array_equal(free, (x == 0) | (x == 57) | (y == 0) | (y == 29))


def test_particle_far_from_others_is_isolated():
    x, y = grid(10, 10)
    x, y = np.r_[x, 50.0], np.r_[y, 50.0]
    free, isolated = detect_free_surface(x, y, 1.3, NO_WALL, 0.0)
    assert isolated[-1] and not free[-1] and isolated.sum() == 1


def test_edges_facing_a_wall_are_excluded():
    x, y = grid(10, 10)
    free, _ = detect_free_surface(x, y, 1.3, tank_walls(9.0), 0.5)
    # 左、下、右の面は壁の辺。残るのは上面だけ(角の2点を含む)
    assert np.array_equal(free, y == 9)


def test_surface_near_a_wall_but_facing_away_stays_free():
    # 壁 x=10 に沿った薄い噴流: 左の面は壁に背を向けているので自由表面、右の面は壁の辺
    x, y = grid(3, 40, dx=0.2, x0=9.5)
    free, _ = detect_free_surface(x, y, 1.3, ((0, 10.0, 1),), 1.0)
    assert free[(x == 9.5)].all()
    assert not free[(x == x.max()) & (y > 0) & (y < 39)].any()
    assert free[(y == 39)].all()         # 先端は上を向いているので自由表面


def test_wall_facing_surface_beyond_contact_distance_stays_free():
    # 壁へ向かう水塊の前面: 壁から contact より遠ければ自由表面のまま
    x, y = grid(10, 10)
    free, _ = detect_free_surface(x, y, 1.3, ((0, 20.0, 1),), 5.0)
    assert free[x == 9].all()


def test_particles_in_a_line_on_the_wall_are_not_spray():
    bx, by = grid(20, 20, dx=0.005, dy=0.005, x0=0.2)
    wy = np.linspace(0.2, 0.25, 500)
    x = np.r_[bx, np.full(500, 0.4), 0.3]
    y = np.r_[by, wy, 0.3]
    walls = tank_walls(0.4)
    _, isolated = detect_free_surface(x, y, 0.0065, walls, 0.005)
    assert isolated[len(bx):].all()      # 壁の線と飛沫は孤立と判定される
    kept = off_wall(x, y, isolated, walls, 0.005)
    assert kept.sum() == 1 and kept[-1]  # 飛沫だけが残る


@requires_database
@pytest.mark.parametrize('run', ['cNPM_damBreak_wall', 'cNPM_grid_rev'])
def test_initial_state_reproduces_the_static_tags_exactly(run):
    ic = scipy.io.loadmat(f'{DATABASE}/{run}/ic_bc/IC_t0.mat')['IC']
    tags = scipy.io.loadmat(f'{DATABASE}/{run}/ic_bc/BC_t0.mat')['id_u1_p'].ravel()
    free, isolated = detect_free_surface(ic[:, 0], ic[:, 1], 1.3 * 0.005, tank_walls(0.4), 0.005)
    assert not isolated.any()
    assert np.array_equal(np.where(free)[0], np.sort(tags))
