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
        ]
    )
    assert cuttable(boxes, GROUND, POLE).tolist() == [True] + [False] * 5
    assert alone(boxes).tolist() == [True, True, False, False, True, True]


def test_a_coat_as_cold_as_the_ground_does_not_leave_a_hole():
    box = standing(250, 240)
    scene, image = scene_with(box)
    coat = region((box[0] + box[2] / 4, box[1] + box[3] / 3, box[2] / 2, box[3] / 4))
    image[coat] = scene[coat]
    body = silhouette(image - scene, box, noise=1)
    assert body[coat].all()
    assert body.sum() == pytest.approx(np.pi / 4 * box[2] * box[3], rel=0.15)
