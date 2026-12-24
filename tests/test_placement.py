import numpy as np
import pytest

from korsaat.placement import (
    alone,
    cut,
    cuttable,
    erase,
    place,
    preparation,
    silhouette,
    stand,
    visible,
)
from korsaat.scene import SHAPE, Ground, region

GROUND = Ground(-16, 0.25, 0.02)
CLEAR_VIEW = np.ones(SHAPE)
POLE = CLEAR_VIEW.copy()
POLE[:, 175:192] = 0


def standing(foot_x, foot_y, share=1.0):
    height = share * float(GROUND.height_at(foot_x, foot_y))
    return np.array([foot_x - 0.2 * height, foot_y - height, 0.4 * height, height])


def scene_with(box, warmth=60.0, seed=0):
    """Düz olmayan bir zemin ve üstünde, zeminden `warmth` kadar parlak bir insan."""
    rows, columns = np.indices(SHAPE)
    scene = 80 + 0.1 * columns + 20 * (rows > 200)
    x, y, width, height = box
    inside = ((columns + 0.5 - x - width / 2) / (width / 2)) ** 2
    inside = inside + ((rows + 0.5 - y - height / 2) / (height / 2)) ** 2 < 1
    return scene, scene + warmth * inside


def test_every_ninth_day_is_for_preparation():
    days = np.repeat([f"202001{day:02d}" for day in range(1, 21)], 3)
    chosen = preparation(days)
    assert sorted(set(days[chosen])) == ["20200101", "20200110", "20200119"]
    assert chosen.sum() == 9


def test_a_person_put_back_in_place_leaves_the_frame_unchanged():
    box = standing(250, 240)
    scene, image = scene_with(box)
    person = cut(image - scene, scene, box, noise=1)
    spot = stand(box, box, GROUND, CLEAR_VIEW)
    np.testing.assert_allclose(spot.shown, box)
    emptied = erase(image, scene, box)
    np.testing.assert_allclose(emptied[region(box)], scene[region(box)])
    for raw in (False, True):
        np.testing.assert_allclose(place(emptied, person, spot, CLEAR_VIEW, raw), image, atol=0.01)


def test_the_moved_person_is_smaller_and_leaves_the_rest_alone():
    near, far = standing(300, 260), standing(120, 130)
    scene, image = scene_with(near)
    spot = stand(far, near, GROUND, CLEAR_VIEW)
    assert spot.shown[3] == pytest.approx(far[3])
    moved = place(scene, cut(image - scene, scene, near, 1), spot, CLEAR_VIEW, raw=False)
    changed = np.abs(moved - scene) > 5
    x, y, width, height = far
    rows, columns = np.nonzero(changed)
    assert rows.min() >= y - 2
    assert rows.max() <= y + height + 2
    assert columns.min() >= x - 2
    assert columns.max() <= x + width + 2
    middle = int(y + height / 2), int(x + width / 2)
    assert moved[middle] - scene[middle] == pytest.approx(60, abs=8)


def test_shrinking_averages_fine_detail_instead_of_picking_pixels():
    near, far = standing(300, 260), standing(120, 130)
    scene = np.full(SHAPE, 80.0)
    stripes = np.zeros(SHAPE)
    stripes[region(near)] = 60
    stripes[:, ::2] *= 0  # bir piksellik çizgiler; ortalaması 30
    spot = stand(far, near, GROUND, CLEAR_VIEW)
    moved = place(scene, cut(stripes, scene, near, 1), spot, CLEAR_VIEW, raw=False)
    x, y, width, height = far
    inside = region((x + 0.25 * width, y + 0.2 * height, 0.5 * width, 0.6 * height))
    np.testing.assert_allclose(moved[inside], 110, atol=8)


def test_a_shrunk_person_gets_the_dark_rim_the_camera_gives():
    near, far = standing(300, 260), standing(120, 130)
    scene, image = np.full(SHAPE, 80.0), np.full(SHAPE, 80.0)
    image[region(near)] += 60
    person = cut(image - scene, scene, near, 1)
    moved = place(scene, person, stand(far, near, GROUND, CLEAR_VIEW), CLEAR_VIEW, raw=False)
    same = place(scene, person, stand(near, near, GROUND, CLEAR_VIEW), CLEAR_VIEW, raw=False)
    assert moved.min() < 80 - 4
    assert same.min() > 80 - 1  # küçülmeyen insana dokunulmaz


def test_raw_keeps_the_persons_brightness_and_poisson_the_contrast():
    near, far = standing(300, 260), standing(60, 150)  # iki yerin zemini farklı parlaklıkta
    scene, image = scene_with(near)
    spot, person = stand(far, near, GROUND, CLEAR_VIEW), cut(image - scene, scene, near, 1)
    middle = int(far[1] + far[3] / 2), int(far[0] + far[2] / 2)
    before = image[int(near[1] + near[3] / 2), int(near[0] + near[2] / 2)]
    assert place(scene, person, spot, CLEAR_VIEW, raw=True)[middle] == pytest.approx(before, abs=8)
    contrast = place(scene, person, spot, CLEAR_VIEW, raw=False)[middle] - scene[middle]
    assert contrast == pytest.approx(60, abs=8)


def test_the_pole_stays_in_front():
    near = standing(300, 260)
    half_hidden = standing(174, 200)  # direğin solunda, sağ yarısı arkada
    half_hidden[2] = 175 - half_hidden[0]  # etiket yalnız görünen kısmı çevreler
    scene, image = scene_with(near)
    spot = stand(half_hidden, near, GROUND, POLE)
    assert spot.whole[0] == pytest.approx(half_hidden[0])  # görünen kenar yerinde kalır
    assert spot.whole[2] > half_hidden[2]
    np.testing.assert_allclose(spot.shown, half_hidden, atol=0.01)
    moved = place(scene, cut(image - scene, scene, near, 1), spot, POLE, raw=True)
    np.testing.assert_array_equal(moved[:, 175:192], scene[:, 175:192])
    assert np.abs(moved - scene)[:, 150:175].max() > 40


def test_someone_coming_out_from_the_other_side_of_the_pole_keeps_the_free_edge():
    near, half_hidden = standing(300, 260), standing(194, 200)
    right = half_hidden[0] + half_hidden[2]
    half_hidden[0], half_hidden[2] = 192, right - 192
    spot = stand(half_hidden, near, GROUND, POLE)
    assert spot.whole[0] + spot.whole[2] == pytest.approx(right)
    np.testing.assert_allclose(spot.shown, half_hidden, atol=0.01)


def test_nobody_is_placed_where_less_than_half_would_show():
    near = standing(300, 260)
    behind, beside = standing(183, 200), standing(168, 200)
    assert not visible(stand(behind, near, GROUND, POLE), behind)
    assert visible(stand(beside, near, GROUND, POLE), beside)


def test_someone_behind_a_fence_is_cut_at_the_fence():
    near, whole = standing(300, 260), standing(340, 180)
    label = whole * [1, 1, 1, 0.6]
    spot = stand(label, near, GROUND, CLEAR_VIEW)
    assert spot.whole[3] == pytest.approx(whole[3], rel=0.01)
    np.testing.assert_allclose(spot.shown[[1, 3]], label[[1, 3]])
    scene, image = scene_with(near)
    moved = place(scene, cut(image - scene, scene, near, 1), spot, CLEAR_VIEW, raw=False)
    fence = int(np.ceil(label[1] + label[3]))
    np.testing.assert_array_equal(moved[fence:], scene[fence:])


def test_a_child_is_not_taken_for_someone_behind_a_fence():
    child = standing(300, 220, share=0.85)
    assert stand(child, standing(300, 260), GROUND, CLEAR_VIEW).whole[3] == pytest.approx(child[3])


def test_only_a_clear_view_of_a_whole_person_is_cut():
    boxes = np.array(
        [
            standing(300, 250),
            standing(60, 120),  # 20 pikselden kısa
            standing(120, 240),
            standing(128, 240),  # öncekinin dibinde
            standing(185, 240),  # direğin arkasında
            standing(240, 285, 0.5),  # yalnız yarısı görünüyor
            standing(240, 200, 1.4),  # kutusu bir insan için fazla uzun
            standing(8, 215),  # sol kenara değiyor
            standing(375, 215),  # sağ kenara değiyor
            standing(80, 287),  # alt kenara değiyor
        ]
    )
    assert cuttable(boxes, GROUND, POLE).tolist() == [True] + [False] * 9
    assert np.flatnonzero(~alone(boxes)).tolist() == [2, 3]


def test_a_coat_as_cold_as_the_ground_does_not_leave_a_hole():
    box = standing(250, 240)
    scene, image = scene_with(box)
    x, y, width, height = box
    coat = region((x, y + 0.25 * height, width, 0.45 * height))  # yalnız baş ve bacaklar sıcak
    image[coat] = scene[coat]
    body = silhouette(image - scene, box, noise=1)
    middle = region((x + 0.35 * width, y + 0.25 * height, 0.3 * width, 0.45 * height))
    assert body[middle].all()


def test_a_cold_bag_at_the_side_does_not_leave_a_hole():
    x, y, width, height = box = (100, 150, 60, 60)  # geniş kutu: bisikletli
    difference = np.zeros(SHAPE)
    difference[region(box)] = 60
    bag = region((x + 0.77 * width, y + 0.4 * height, 11, 11))
    difference[bag] = 0
    body = silhouette(difference, box, noise=1)
    assert body[bag].all()
    assert body.sum() == pytest.approx(width * height, rel=0.1)
