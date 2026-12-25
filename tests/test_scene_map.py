import numpy as np
import pytest

from korsaat.scene_map import (
    COLUMNS,
    RARE_CELLS,
    cell_centers,
    cell_rate,
    compare_maps,
    examine,
    foot_cell,
    frames_with_people_in,
    guess_from_height,
    map_cells,
    mean_by_day,
    measured_cells,
    rank_people,
    rate_of_height,
    weakest_cells,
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


def test_the_center_of_a_cell_is_in_that_cell():
    x, y = cell_centers(np.arange(12 * COLUMNS))
    boxes = np.column_stack([x - 1, y - 5, np.full(len(x), 2), np.full(len(x), 5)])
    assert foot_cell(boxes).tolist() == list(range(12 * COLUMNS))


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


def test_the_weakest_fifth_starts_from_the_worst_cell():
    cells = np.repeat(np.arange(10), 20)
    found = np.arange(200) % 20 < np.repeat([20, 19, 5, 18, 17, 16, 15, 3, 14, 13], 20)
    assert weakest_cells(cells, found).tolist() == [7, 2]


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


def test_a_fixed_guess_replaces_the_labelled_heights():
    day, _, cell, heights, found = record(
        lambda _, cell: 0.3 + 0.1 * ROW[cell] - 0.25 * BLIND[cell]
    )
    placed = day, cell, found
    by_label = compare_maps((day, cell, heights, found), placed, CELLS)
    knows_nothing = compare_maps((day, cell, heights, found), placed, CELLS, guess=CELLS % 8)
    knows_all = compare_maps((day, cell, heights, found), placed, CELLS, guess=-1.0 * BLIND + ROW)
    assert knows_nothing.agreement == by_label.agreement
    assert knows_nothing.distance.value < by_label.distance.value < knows_all.distance.value


def rare_exam(chance, told, days=60):
    """Seyrek hücrelerden geçen birkaç insan ve aynı günlerde oraya konanlar."""
    weather, turn = np.arange(days) % 2 == 1, np.arange(len(RARE_CELLS))
    sides = []
    for rate, per_cell, seed in ((chance, 2, 1), (told, 10, 2)):
        rng = np.random.default_rng(seed)
        day, place, _ = (x.ravel() for x in np.indices((days, len(turn), per_cell)))
        found = rng.random(day.size) < rate(weather[day], place)
        sides.append((day, weather[day], RARE_CELLS[place], found))
    return rank_people(*sides, RARE_CELLS, guess=turn)


def hidden(_, place):
    return np.where(place % 3 == 0, 0.2, 0.8)


def test_a_map_that_knows_the_hidden_places_ranks_people_better():
    exam = rare_exam(hidden, hidden)
    assert exam.agreement.value > 0.75
    assert exam.gain.low > 0


def test_a_map_that_only_repeats_the_distance_ranks_no_better():
    exam = rare_exam(hidden, lambda _, place: 0.3 + 0.02 * place)
    assert exam.gain.low < 0


def test_equal_notes_count_as_a_coin_toss():
    assert rare_exam(hidden, lambda _, place: np.ones(len(place))).agreement.value == 0.5


def test_people_are_only_compared_within_the_same_weather():
    by_weather_alone = rare_exam(
        lambda warm, _: np.where(warm, 0.2, 0.9), lambda warm, _: np.where(warm, 0.2, 0.9)
    )
    assert by_weather_alone.agreement.value == pytest.approx(0.5, abs=0.06)


def test_the_rare_cells_are_sorted_and_apart():
    assert len(RARE_CELLS) == 20
    assert (np.diff(RARE_CELLS) > 0).all()


def test_only_frames_with_a_measured_person_in_the_cell_are_wanted():
    seen, elsewhere, too_small = [100, 50, 10, 30], [300, 50, 10, 30], [100, 75, 2, 5]
    crowd = [[100, 50, 10, 30], [103, 50, 10, 30]]
    boxes, frame = [seen, elsewhere, too_small, *crowd, elsewhere, seen], [0, 1, 2, 3, 3, 4, 4]
    cell = foot_cell([seen])
    assert frames_with_people_in(cell, frame, boxes).tolist() == [0, 4]


def test_new_people_are_judged_by_the_people_already_measured():
    known_heights, known_halves = np.tile(np.arange(1, 101), 2), np.repeat(["A", "B"], 100)
    found = np.where(known_halves == "A", known_heights > 50, known_heights > 20)
    known = known_heights, known_halves, found
    assert guess_from_height([30, 30, 200], ["A", "B", "A"], known).tolist() == [0, 1, 1]


def test_a_cell_is_measured_only_with_enough_days_in_all_four_groups():
    day, half, cell, _, found = record(lambda _, cell: np.full(len(cell), 0.7))
    warm = day % 4 >= 2
    rates = measured_cells(cell, day, half, warm, found)
    assert list(rates) == CELLS.tolist()
    thin = (cell == 3) & warm & (half == "A") & (day > 30)
    rates = measured_cells(cell[~thin], day[~thin], half[~thin], warm[~thin], found[~thin])
    assert 3 not in rates


def test_cold_and_warm_days_are_measured_apart():
    day, half, cell, _, _ = record(lambda _, cell: np.full(len(cell), 0.5))
    warm = day % 4 >= 2
    cold_rate, warm_rate = measured_cells(cell, day, half, warm, ~warm)[0]
    assert (cold_rate.value, warm_rate.value) == (1, 0)
