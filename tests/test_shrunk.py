import numpy as np
import pytest

from korsaat.shrunk import cell_changes, equal_alarm_score, gathered, surely_lost
from korsaat.stats import Interval

DAYS, PER_DAY = 60, 40


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr("korsaat.stats.RESAMPLES", 1000)


def test_a_shift_in_every_score_is_undone_by_the_new_limit():
    alarms = np.random.default_rng(0).uniform(0.05, 0.6, 500)
    allowed = (alarms >= 0.25).sum()
    moved = alarms - 0.04
    assert (moved >= 0.25).sum() < allowed
    score = equal_alarm_score(moved, allowed)
    assert (moved >= score).sum() == allowed
    assert score == pytest.approx(0.21, abs=0.005)


def test_a_limit_is_not_guessed_from_too_few_boxes():
    with pytest.raises(ValueError, match="bulunamaz"):
        equal_alarm_score([0.3, 0.2], 2)


def crowd(lost, seed=0):
    """Dört hücreden geçen insanlar; `lost` hücre başına kaybedilen pay."""
    rng = np.random.default_rng(seed)
    day, _ = (axis.ravel() for axis in np.indices((DAYS, PER_DAY)))
    cell = rng.integers(0, 4, day.size)
    before = rng.random(day.size) < 0.8
    after = before & (rng.random(day.size) >= np.array(lost)[cell])
    return day, cell, before, after


def test_a_loss_in_one_cell_is_found_there_and_nowhere_else():
    changes = cell_changes(*crowd((0, 0, 0.3, 0)))
    assert changes[2].high < -0.1
    assert [changes[cell].value for cell in (0, 1, 3)] == [0, 0, 0]
    assert surely_lost(changes, 0.05) == [2]


def test_a_cell_is_lost_only_when_its_whole_interval_is_below_the_limit():
    changes = {3: Interval(-0.08, -0.15, -0.02), 7: Interval(-0.09, -0.12, -0.06)}
    assert surely_lost(changes, 0.05) == [7]


def test_a_small_loss_everywhere_is_not_called_a_lost_cell():
    assert surely_lost(cell_changes(*crowd((0.02,) * 4)), 0.05) == []


def test_people_found_only_by_the_small_model_count_as_a_gain():
    day, cell, before, _ = crowd((0,) * 4)
    assert all(
        change.value > 0 for change in cell_changes(day, cell, before, before | True).values()
    )


def test_a_loss_gathered_in_the_weak_cells_is_told_from_an_even_one():
    day, cell, before, after = crowd((0.2, 0, 0, 0))
    assert gathered(day, cell == 0, before, after).high < 0
    day, cell, before, after = crowd((0.05,) * 4)
    even = gathered(day, cell == 0, before, after)
    assert even.low < 0 < even.high
