import numpy as np
import pytest

from korsaat.scene_map import (
    COLUMNS,
    cell_rate,
    compare_maps,
    examine,
    foot_cell,
    map_cells,
    mean_by_day,
    rate_of_height,
    worst_elsewhere,
)

CELLS = np.arange(40)
ROW = CELLS // 8  # beş sıra; ön sıradaki insan görüntüde uzun, arkadaki kısa
BLIND = np.isin(CELLS, [3, 12, 21, 30, 39])  # her sırada bir hücre


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr("korsaat.stats.RESAMPLES", 1000)


def record(chance, days=80, per_cell=6, seed=0):
    """Her gün her hücreden birkaç insan geçiren yapay kayıt.

    `chance(day, cell)` bir insanın bulunma olasılığını verir.
    """
    rng = np.random.default_rng(seed)
    day, cell, _ = (axis.ravel() for axis in np.indices((days, len(CELLS), per_cell)))
    heights = 10 + 10 * ROW[cell] + rng.normal(0, 3, day.size)
    halves = np.where(day % 2 == 0, "A", "B")
    return day, halves, cell, heights, rng.random(day.size) < chance(day, cell)


def passes(exam):
    return exam.agreement.value >= 0.6 and exam.gain.low > 0


def test_people_are_counted_where_their_feet_are():
    head_in_the_cell_above = [100, 20, 8, 20]
    at_the_far_corner, past_the_edge = [380, 268, 4, 20], [382, 270, 8, 20]
    first, *last = foot_cell([head_in_the_cell_above, at_the_far_corner, past_the_edge])
    assert first == 1 * COLUMNS + 4
    assert last == [12 * COLUMNS - 1] * 2


def test_a_cell_needs_enough_days_in_every_part():
    days = np.concatenate([np.arange(20), np.arange(20), [0, 1]])
    cells = np.concatenate([np.full(20, 5), np.full(20, 7), [7, 7]])
    evenly = days % 2
    assert map_cells(cells, days, evenly).tolist() == [5, 7]
    one_day_short = np.where(cells == 7, days < 9, evenly)
    assert map_cells(cells, days, one_day_short).tolist() == [5]


def test_the_distance_guess_uses_only_its_own_days():
    halves, heights = np.repeat(["A", "B"], 100), np.tile(np.arange(100), 2)
    guess = rate_of_height(heights, halves, halves == "A")
    assert guess.tolist() == [1] * 100 + [0] * 100


def test_a_blind_spot_that_stays_put_passes():
    exam = examine(
        *record(lambda day, cell: np.where(BLIND[cell], 0.5, 0.6 + 0.08 * ROW[cell])), CELLS
    )
    assert passes(exam)
    assert exam.distance.value < exam.agreement.value


def test_a_map_that_only_repeats_the_distance_does_not_pass():
    exam = examine(*record(lambda day, cell: 0.5 + 0.1 * ROW[cell]), CELLS)
    assert exam.agreement.value > 0.8  # birinci şart tek başına geçerdi
    assert exam.gain.low < 0


def test_blind_spots_that_move_every_day_do_not_pass():
    exam = examine(*record(lambda day, cell: np.where((cell + day) % 8 == 0, 0.1, 0.8)), CELLS)
    assert exam.agreement.value < 0.6


def test_more_people_on_the_same_days_are_not_more_evidence():
    people = record(lambda day, cell: 0.5 + 0.1 * ROW[cell])
    crowded = [np.repeat(column, 10) for column in people]
    assert np.allclose(examine(*crowded, CELLS), examine(*people, CELLS))


def test_the_intervals_hold_what_other_days_would_show():
    # Aynı sahne 40 kez baştan kaydedilir; her aralık, hepsinin ortalamasını tutmalı.
    def chance(day, cell):
        return np.where(BLIND[cell], 0.6, 0.6 + 0.08 * ROW[cell])

    records = [record(chance, days=40, per_cell=4, seed=seed) for seed in range(40)]
    exams = np.array([examine(*people, CELLS) for people in records])  # (tekrar, sayı, aralık)
    expected = exams[:, :, 0].mean(axis=0)
    held = (exams[:, :, 1] <= expected) & (expected <= exams[:, :, 2])
    assert (held.mean(axis=0) >= 0.9).all()
    wide = (exams[:, :, 2] - exams[:, :, 1]).mean(axis=0)
    assert (wide < 8 * exams[:, :, 0].std(axis=0)).all()  # gereksiz geniş de olmamalı


def test_the_worst_places_are_picked_on_the_other_days():
    halves = np.repeat(["A", "B"], 50)
    cells = np.tile(np.repeat(np.arange(5), 10), 2)
    found = np.ones(100)
    found[(halves == "A") & (cells == 1)] = 0  # A'da en kötü hücre 1, B'de 3
    found[(halves == "B") & (cells == 3)] = 0
    chosen = worst_elsewhere(halves, cells, found)
    assert np.unique(cells[chosen & (halves == "B")]).tolist() == [1]
    assert np.unique(cells[chosen & (halves == "A")]).tolist() == [3]
    assert found[chosen].all()  # aynı günlerde seçilse ikisi de sıfır çıkardı


def test_a_cell_where_nobody_was_missed_is_not_certain():
    days = np.repeat(np.arange(20), 5)
    rate = cell_rate(days, np.ones(100))
    assert rate.value == rate.high == 1
    assert rate.low == pytest.approx(0.832, abs=0.001)  # 20 denemede 20 başarı
    some_missed = np.arange(100) % 7 > 0
    assert cell_rate(days, some_missed) == mean_by_day(days, some_missed)


def place_people(chance, days=80, per_cell=6, seed=1):
    """Aynı günlerde her hücreye konan insanlar."""
    day, _, cell, _, found = record(chance, days, per_cell, seed)
    return day, cell, found


def compare(placed_chance):
    day, _, cell, height, found = record(
        lambda day, cell: 0.55 + 0.08 * ROW[cell] - 0.3 * BLIND[cell]
    )
    return compare_maps((day, cell, height, found), place_people(placed_chance), CELLS, draws=1000)


def test_placed_people_that_know_the_blind_cells_pass():
    exam = compare(lambda day, cell: 0.7 + 0.05 * ROW[cell] - 0.25 * BLIND[cell])
    assert passes(exam)  # oranlar gerçekten yüksek olabilir, sıra tutsun yeter
    assert exam.agreement.value > exam.distance.value


def test_placed_people_that_know_only_the_distance_do_not_pass():
    exam = compare(lambda day, cell: 0.55 + 0.08 * ROW[cell])
    assert exam.agreement.value >= 0.6
    assert not passes(exam)


def test_cells_outside_the_map_do_not_change_the_comparison():
    real = record(lambda day, cell: 0.55 + 0.08 * ROW[cell] - 0.3 * BLIND[cell])
    day, _, cell, height, found = real
    placed = place_people(lambda day, cell: 0.5 + 0.08 * ROW[cell])
    whole = compare_maps((day, cell, height, found), placed, CELLS[:30], draws=200)
    inside = placed[1] < 30
    only = tuple(column[inside] for column in placed)
    assert compare_maps((day, cell, height, found), only, CELLS[:30], draws=200) == whole
