import numpy as np
import pytest

from korsaat.scene import (
    SHAPE,
    Cable,
    Ground,
    empty_scene,
    fit_ground,
    known_ground,
    person_area,
    region,
    seen_beside,
    seen_map,
)


def walkers(ground, count=400, seed=0):
    """Düz zeminde yürüyen, boyları biraz farklı insanlar."""
    rng = np.random.default_rng(seed)
    foot_x, foot_y = rng.uniform(20, 360, count), rng.uniform(110, 280, count)
    height = ground.height_at(foot_x, foot_y) * rng.normal(1, 0.05, count)
    width = 0.4 * height
    return np.column_stack([foot_x - width / 2, foot_y - height, width, height])


def test_the_ground_is_found_even_when_some_people_are_half_hidden():
    truth = Ground(-16, 0.25, 0.02)
    boxes = walkers(truth)
    boxes[::6, 3] *= 0.5  # altı insanın birinin bacakları görünmüyor
    found = fit_ground(boxes)
    for foot in ((60, 120), (200, 200), (340, 270)):
        assert found.height_at(*foot) == pytest.approx(truth.height_at(*foot), rel=0.05)


def test_height_from_the_head_agrees_with_height_from_the_feet():
    ground = Ground(-16, 0.25, 0.02)
    height = ground.height_at(200, 220)
    assert ground.height_under(220 - height, 200) == pytest.approx(height)


def test_the_empty_scene_has_nobody_in_it():
    street = np.add.outer(np.arange(SHAPE[0]), np.arange(SHAPE[1])) / 4.0
    frames, hidden = [], []
    for step in range(6):
        box = (50 + 20 * step, 100, 10, 30)  # yürüyen
        frame = street.copy()
        frame[region(box)] = 250
        frames.append(frame)
        hidden.append(person_area([box]))
    np.testing.assert_allclose(empty_scene(np.array(frames), np.array(hidden)), street)


def test_the_ground_behind_someone_who_never_moves_is_unknown():
    frames, hidden = np.full((6, *SHAPE), 90.0), np.zeros((6, *SHAPE), bool)
    still = region((200, 100, 10, 30))
    frames[:, *still], hidden[:, *still] = 250, True
    known = known_ground(hidden)
    assert not known[still].any()
    assert known.sum() == known.size - 10 * 30
    np.testing.assert_allclose(empty_scene(frames, hidden), 90)  # insan değil, en yakın zemin


def test_ground_seen_only_once_is_not_trusted():
    hidden = np.ones((6, *SHAPE), bool)
    hidden[0, :, :100] = False  # bir karede göründü
    hidden[1:3, :, 200:] = False  # iki karede göründü
    known = known_ground(hidden)
    assert not known[:, :200].any()
    assert known[:, 200:].all()


def test_a_cable_hides_only_the_strip_it_covers():
    cable = Cable(100, 200, 200, 220)
    true_share = np.interp(np.abs(cable.distance()), [0.5, 1.5], [0.3, 1])
    passes = np.full(SHAPE, 50.0)
    dim = 0.9  # görünen pay her yerde aynı oranda düşük ölçülse de sonuç değişmez
    middles, shares = seen_beside(cable, dim * true_share * passes, passes)
    assert shares[len(shares) // 2] == pytest.approx(0.3, abs=0.01)
    assert shares[0] == shares[-1] == pytest.approx(1, abs=0.01)

    seen = seen_map([(0, 50, 60), (SHAPE[0], 50, 60)], [(cable, middles, shares)])
    assert (seen[:, 50:61] == 0).all()
    assert seen[150, 210] == pytest.approx(0.3, abs=0.01)
    below_the_measured_rows = seen[250, 230]
    assert below_the_measured_rows == pytest.approx(0.3, abs=0.01)
    assert (seen[100:200, 224:] == 1).all()
    assert (seen[100:200, 62:196] == 1).all()
