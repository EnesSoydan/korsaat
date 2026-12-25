import numpy as np
import pytest

from korsaat.second_look import Window, choose_window, inside, join

WINDOW = Window(40, 60)  # 40-328 ve 60-156 arası
FAR = [100, 100, 105, 111]  # uzaktaki insan: 5x11 piksel
NEAR = [200, 100, 212, 130]  # yakındaki: 30 piksel boyunda


def boxes(*rows):
    return np.array(rows, np.float32).reshape(-1, 5)


def scores(first, second, window=WINDOW):
    """Birleşen kutuların güveni, yerlerine göre."""
    return {
        tuple(box[:4].tolist()): float(box[4])
        for box in join(boxes(*first), boxes(*second), window)
    }


def test_the_window_is_centred_on_the_middle_of_the_missed_people():
    around = [[195, 95, 10, 20], [190, 90, 10, 20], [200, 100, 10, 20], [380, 280, 4, 8]]
    middle_x, middle_y = np.median([200, 195, 205, 382]), np.median([105, 100, 110, 284])
    assert choose_window(around) == (round(middle_x - 144), round(middle_y - 48), 288, 96)


def test_the_window_stays_in_the_frame():
    assert choose_window([[0, 0, 4, 8]]) == (0, 0, 288, 96)
    assert choose_window([[380, 280, 4, 8]]) == (96, 192, 288, 96)


def test_a_person_cut_by_the_window_is_left_to_the_first_look():
    left, top, right, bottom = 40, 60, 328, 156
    whole = [left + 3, top + 3, right - 3, bottom - 3]
    assert inside(boxes([*whole, 1]), WINDOW).all()
    for side, edge in enumerate((left + 2, top + 2, right - 2, bottom - 2)):
        cut = [*whole]
        cut[side] = edge
        assert not inside(boxes([*cut, 1]), WINDOW).any()


def test_a_window_edge_on_the_frame_edge_cuts_nobody():
    corner = Window(0, 192)
    assert inside(boxes([0, 200, 10, 288, 1]), corner).all()
    assert inside(boxes([374, 0, 384, 20, 1]), Window(96, 0)).all()
    assert not inside(boxes([280, 200, 288, 220, 1]), corner).any()


def test_a_far_person_gets_the_mean_of_both_looks():
    shifted = [100, 100, 106, 111]
    assert scores([[*FAR, 0.2]], [[*shifted, 0.5]]) == {tuple(shifted): pytest.approx(0.35)}
    assert scores([[*FAR, 0.5]], [[*shifted, 0.2]]) == {tuple(FAR): pytest.approx(0.35)}


def test_a_far_person_seen_in_one_look_keeps_half_the_score():
    assert scores([[*FAR, 0.6]], []) == {tuple(FAR): pytest.approx(0.3)}
    assert scores([], [[*FAR, 0.6]]) == {tuple(FAR): pytest.approx(0.3)}


def test_a_near_person_is_left_to_the_first_look():
    taller = [200, 99, 212, 131]
    assert scores([[*NEAR, 0.4]], [[*taller, 0.9]]) == {tuple(NEAR): pytest.approx(0.4)}
    assert scores([], [[*NEAR, 0.9]]) == {}


def test_nothing_changes_outside_the_window():
    outside = [350, 100, 355, 111]
    assert scores([[*outside, 0.4]], [[*outside, 0.9]]) == {tuple(outside): pytest.approx(0.4)}


def test_one_box_does_not_raise_two_people():
    between = [101.875, 100, 106.875, 111]  # ikisine de 0,45 IoU ile oturuyor
    beside = [103.75, 100, 108.75, 111]
    joined = scores([[*FAR, 0.4], [*beside, 0.3]], [[*between, 0.6]])
    assert joined == {tuple(between): pytest.approx(0.5), tuple(beside): pytest.approx(0.15)}


def test_the_closest_box_is_the_partner():
    shifted = [102, 100, 107, 111]
    joined = scores([[*FAR, 0.4]], [[*shifted, 0.9], [*FAR, 0.3]])
    assert joined == {tuple(FAR): pytest.approx(0.35), tuple(shifted): pytest.approx(0.45)}


def test_two_boxes_on_one_person_leave_the_surer_one():
    wider = [100, 100, 107, 111]  # iki insan sayılamayacak kadar üst üste: 0,71
    joined = scores([[*FAR, 0.4], [*wider, 0.3]], [[*FAR, 0.4]])
    assert joined == {tuple(FAR): pytest.approx(0.4)}


def test_empty_looks():
    assert join(boxes(), boxes(), WINDOW).shape == (0, 5)
