import numpy as np
import pytest

from korsaat.scene import SHAPE, Ground
from korsaat.scene_map import COLUMNS
from korsaat.surfaces import (
    group_surfaces,
    hidden_height,
    hidden_points,
    relative_warmth,
    road_surfaces,
)

FLAT = Ground(base=40, down=0, right=0)  # her yerde 40 piksel görünen insan
ROAD, WALL, BOX = 0, 1, 2


@pytest.fixture
def street():
    """Üstte duvar, altında yol, yolun ortasında bir kutu."""
    surface = np.full(SHAPE, ROAD)
    surface[:100] = WALL
    surface[180:200, 100:140] = BOX
    return surface


def warming(street, noise=0.05, seed=0):
    """Her yüzeyin kendi ısınma eğrisi; aralarındaki tek fark günün hangi saatinde ısındıkları."""
    hours = np.arange(24)[:, None, None]
    curves = np.cos(2 * np.pi * (hours - 5 * street) / 24)
    return curves + np.random.default_rng(seed).normal(0, noise, curves.shape)


def test_the_cameras_own_brightness_setting_does_not_matter():
    scene = np.random.default_rng(0).uniform(40, 200, SHAPE)
    assert np.allclose(relative_warmth(1.7 * scene + 25), relative_warmth(scene))


def test_places_that_warm_alike_become_one_surface(street):
    surface = group_surfaces(warming(street), 3)
    names = [np.unique(surface[street == kind]) for kind in (ROAD, WALL, BOX)]
    assert [len(name) for name in names] == [1, 1, 1]
    assert len(np.unique(np.concatenate(names))) == 3


def test_smoothing_removes_single_odd_pixels(street):
    curves = warming(street)
    curves[:, 250, 50] = curves[:, 20, 20]  # yolun ortasında, duvar gibi ısınan tek piksel
    rough, smooth = group_surfaces(curves, 3), group_surfaces(curves, 3, smooth=3)
    assert rough[250, 50] != rough[250, 60]
    assert smooth[250, 50] == smooth[250, 60]


def test_the_road_is_where_people_step(street):
    feet = [(x, y) for x in range(150, 380, 10) for y in range(120, 280, 10)]
    on_the_box = (120, 190)
    assert road_surfaces(street, [*feet, on_the_box]).tolist() == [ROAD]


def test_only_what_stands_nearer_than_the_feet_hides_someone(street):
    covered = hidden_height(street, [ROAD], FLAT)
    behind, in_front, beside = covered[189, 120], covered[210, 120], covered[189, 60]
    assert behind == 10  # kutunun üst ucu 180. satır, ayak 189. satırda
    assert (in_front, beside) == (0, 0)


def test_people_are_counted_where_their_visible_part_ends(street):
    covered = hidden_height(street, [ROAD], FLAT)
    points, short = hidden_points(covered, FLAT, 0.85)
    box_top = 7 * COLUMNS + 4  # kutunun üst ucunun bulunduğu hücre: 168-192 satır, 96-120 sütun
    assert short[box_top] > 0
    assert short[box_top + COLUMNS] == 0  # kutunun arkasındakiler bir alttaki hücreye yazılmaz
    assert short[8 * COLUMNS + 12] == 0
    assert points[8 * COLUMNS + 12] == 24 * 24


def test_nobody_stands_where_less_than_half_would_show(street):
    street[150:200, 100:140] = BOX
    points, _ = hidden_points(hidden_height(street, [ROAD], FLAT), FLAT, 0.85)
    open_road = 24 * 24
    assert points[8 * COLUMNS + 4] < open_road  # 192-200. satırlarda kutu 40 pikselden fazla örter
