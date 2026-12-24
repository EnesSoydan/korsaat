import numpy as np
import pytest

from korsaat.recall import (
    compare_frames,
    crowded,
    enters_gate,
    found_people,
    frame_scores,
    hour_gap,
    rate_by_hour,
    size_group,
)

PERSON = [100, 100, 108, 120]  # LTDv2'de uzaktaki bir insan bu kadar: 8x20 piksel
SMALL, LARGE = 0, 1


def record(chance, days=80, per_hour=6, small_share=None, seed=0):
    """Her gün, her saat birkaç insan geçiren yapay kayıt.

    `chance(hour, size)` bulunma olasılığını, `small_share(hour)` uzaktan geçenlerin payını verir.
    """
    rng = np.random.default_rng(seed)
    day, hour, _ = (axis.ravel() for axis in np.indices((days, 24, per_hour)))
    share = 0.5 if small_share is None else small_share(hour)
    size = np.where(rng.random(day.size) < share, SMALL, LARGE)
    return day, hour, size, rng.random(day.size) < chance(hour, size)


def test_person_is_found_only_by_a_well_placed_box():
    one_pixel_off, half_a_body_off = [101, 100, 109, 120], [104, 100, 112, 120]
    assert found_people([PERSON], [one_pixel_off], [0.9]).tolist() == [True]
    assert found_people([PERSON], [half_a_body_off], [0.9]).tolist() == [False]


def test_each_box_finds_one_person():
    neighbour = [102, 100, 110, 120]
    closer_to_person = [100, 100, 109, 120]
    people = [PERSON, neighbour]
    assert found_people(people, [PERSON], [0.9]).tolist() == [True, False]
    assert found_people(people, [PERSON, closer_to_person], [0.9, 0.8]).tolist() == [True, True]


def test_empty_frames():
    assert found_people([PERSON], [], []).tolist() == [False]
    assert found_people([], [PERSON], [0.9]).size == 0


def test_boxes_are_compared_only_with_people_in_the_same_frame():
    here, there = [100, 100, 8, 20], [200, 100, 8, 20]  # etiketler x, y, en, boy
    box_here, box_there = [100, 100, 108, 120], [200, 100, 208, 120]
    guesses = [
        np.array([[*box_here, 0.9]]),  # karede kimse yok: yanlış alarm
        np.array([[*box_there, 0.9], [*box_here, 0.2]]),  # ikincisine model güvenmiyor
        np.array([[*box_there, 0.2]]),  # boşa çizilmiş, ama model buna da güvenmiyor
        np.array([[*box_here, 0.3], [*box_here, 0.8], [*box_there, 0.25]]),  # aynı insana iki kutu
    ]
    found, alarms = compare_frames([1, 1, 2, 3], [here, there, here, here], guesses)
    assert found.tolist() == [False, True, False, True]
    assert alarms.tolist() == [1, 0, 0, 2]


def test_the_limit_can_be_chosen_after_the_boxes_are_matched():
    rng = np.random.default_rng(0)
    frames, people, guesses = [], [], []
    for frame in range(200):
        own = np.column_stack([rng.uniform(0, 60, (3, 2)), np.full((3, 2), (10, 25))])
        near = np.repeat(own, 3, axis=0)
        near[:, :2] += rng.normal(0, 3, (9, 2))
        frames += [frame] * 3
        people += own.tolist()
        guesses.append(np.column_stack([near[:, :2], near[:, :2] + near[:, 2:], rng.random(9)]))
    scores = frame_scores(frames, people, guesses)
    for limit in (0.1, 0.25, 0.7):
        above = [drawn[drawn[:, 4] >= limit] for drawn in guesses]
        only = frame_scores(frames, people, above)
        assert (scores.person >= limit).tolist() == (only.person > 0).tolist()
        assert (scores.alarm >= limit).sum() == len(only.alarm)


def test_people_out_of_frame_order_are_refused():
    with pytest.raises(ValueError, match="sırasında"):
        compare_frames([1, 0], [[0, 0, 8, 20]] * 2, [np.empty((0, 5))] * 2)


def test_tiny_and_overlapping_people_stay_out_of_the_gate():
    tiny, near_enough = [50, 50, 4, 7], [80, 50, 4, 8]
    behind, in_front = [200, 100, 10, 20], [205, 100, 10, 20]  # yarı yarıya iç içe
    assert enters_gate([0] * 4, [tiny, near_enough, behind, in_front]).tolist() == [
        False,
        True,
        False,
        False,
    ]


def test_only_the_covered_person_counts_as_crowded():
    large, small = [100, 100, 30, 60], [125, 100, 6, 14]  # küçüğün çoğu büyüğün kutusunda
    assert crowded([0, 0], [large, small]).tolist() == [False, True]
    assert crowded([0, 1], [large, small]).tolist() == [False, False]  # ayrı kareler


def test_size_groups_follow_box_height():
    heights = [8, 14.9, 15, 23.9, 24, 90]
    assert size_group([[0, 0, 10, height] for height in heights]).tolist() == [0, 0, 1, 1, 2, 2]


def test_equal_hours_rarely_look_different(monkeypatch):
    monkeypatch.setattr("korsaat.stats.RESAMPLES", 1000)
    false_claims = 0
    for seed in range(60):
        equal_hours = record(lambda hour, size: 0.7, days=40, per_hour=3, seed=seed)
        false_claims += hour_gap(*equal_hours).gap.low > 0
    assert false_claims <= 8  # 60 kayıtta %5'in beklenen karşılığı 3


def test_real_drop_is_found_at_the_right_hour():
    result = hour_gap(*record(lambda hour, size: np.where(hour == 15, 0.5, 0.9)))
    assert result.worst == 15
    assert 0.3 < result.gap.low < 0.4 < result.gap.high


def test_a_pair_chosen_beforehand_gets_a_narrower_interval():
    drops_at_night = record(lambda hour, size: np.where(hour < 4, 0.7, 0.9), days=30)
    all_pairs, chosen = hour_gap(*drops_at_night), hour_gap(*drops_at_night, only=(2, 14))
    assert (chosen.best, chosen.worst) == (14, 2)
    width = [result.gap.high - result.gap.low for result in (chosen, all_pairs)]
    assert width[0] < 0.8 * width[1]


def test_distant_people_do_not_make_an_hour_look_bad():
    day, hour, size, found = record(
        lambda hour, size: np.where(size == SMALL, 0.4, 0.9),
        small_share=lambda hour: np.where(hour == 14, 0.9, 0.3),
    )
    ignoring_size = hour_gap(day, hour, np.zeros_like(size), found)
    assert ignoring_size.worst == 14
    assert ignoring_size.gap.low > 0.2
    assert hour_gap(day, hour, size, found).gap.low <= 0


def test_hours_seen_on_few_days_are_left_out():
    day, hour, size, found = record(lambda hour, size: np.where(hour == 3, 0.0, 0.8))
    keep = (hour != 3) | (day < 5)
    kept = day[keep], hour[keep], size[keep], found[keep]
    assert set(rate_by_hour(*kept)) == set(range(24)) - {3}
    assert hour_gap(*kept).worst != 3


def test_too_little_data_is_refused():
    with pytest.raises(ValueError, match="iki saat yok"):
        hour_gap(*record(lambda hour, size: 0.8, days=8))
