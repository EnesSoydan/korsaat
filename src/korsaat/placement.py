"""Kayıttaki bir insanı keser, aynı klibin bir karesinde başka bir yere koyar.

İnsan, arkasındaki boş zeminden farkı olarak taşınır; böylece kesim yerinin zemini onunla gelmez.
Kutular x, y, en, boy sırasındadır. Kurallar ve nedenleri docs/tasarim.md dosyasında.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike
from scipy import ndimage

from korsaat.scene import SHAPE, Ground, region

PREPARE_EVERY = 9  # her dokuzuncu gün yöntemi ayarlamak içindir, ölçüme girmez
MIN_CUT_HEIGHT = 20  # piksel; daha küçük insandan kesilen görüntü birkaç noktadan ibaret
MAX_ENLARGE = 1.1
FULL_SHARE = 0.8  # etiket beklenen boyun bundan azıysa insanın altı bir şeyin arkasında kalmıştır
TALLEST_SHARE = 1.25
EDGE = 2.0  # piksel; bu kadar yakın kutu direğe ya da görüntünün kenarına değiyor sayılır
CLEAR = 0.8  # engelin ardından bundan azı görünen piksel örtülü sayılır
MAX_HIDDEN = 0.02  # kesilecek kutuda örtülü piksellerin payı
HALF = 0.5  # konunca yarısından azı görünecek insan konmaz
RAW = True  # hazırlık günlerinde gerçeğe yakın çıkan yöntem


class Cut(NamedTuple):
    """Kesilmiş bir insan: kutusu, zeminden farkı, silueti ve arkasındaki zemin."""

    box: np.ndarray
    difference: np.ndarray
    body: np.ndarray
    scene: np.ndarray


class Spot(NamedTuple):
    """İnsanın konacağı yer: bütün gövdesinin kutusu, alttan kesileceği satır, görünen kısmı."""

    whole: np.ndarray
    floor: float  # bacakları gizlenmiyorsa sonsuz
    shown: np.ndarray


def preparation(days: ArrayLike) -> np.ndarray:
    """Hazırlık günlerinin kareleri."""
    days = np.asarray(days)
    return np.isin(days, np.unique(days)[::PREPARE_EVERY])


def cuttable(boxes: ArrayLike, ground: Ground, seen: np.ndarray) -> np.ndarray:
    """Bir karedeki insanlardan hangileri temiz kesilebilir?

    Arkasındaki zemini bilinmeyen insan da kesilemez; `seen` orada sıfır verilir.
    """
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    x, y, width, height = boxes.T
    share = height / ground.height_at(x + width / 2, y + height)
    good = (height >= MIN_CUT_HEIGHT) & (share >= FULL_SHARE) & (share <= TALLEST_SHARE)
    good &= (np.minimum(x, y) > EDGE) & alone(boxes)
    good &= (x + width < SHAPE[1] - EDGE) & (y + height < SHAPE[0] - EDGE)
    for person in np.flatnonzero(good):
        good[person] = (seen[region(boxes[person])] < CLEAR).mean() <= MAX_HIDDEN
    return good


def alone(boxes: ArrayLike) -> np.ndarray:
    """Çevresindeki dar şeride başka kimsenin kutusu girmeyen insanlar."""
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    low, high = boxes[:, :2], boxes[:, :2] + boxes[:, 2:]
    space = margin(boxes[:, 3])[:, None, None]
    near = (low[None] < high[:, None] + space) & (high[None] > low[:, None] - space)
    return near.all(axis=2).sum(axis=1) == 1  # yalnız kendisi


def margin(height: ArrayLike) -> np.ndarray:
    """Kutunun dışında kalan saç, ayak ve bulanık kenar için pay, piksel."""
    return np.maximum(2.0, 0.1 * np.asarray(height, float))


def cut(difference: np.ndarray, scene: np.ndarray, box: ArrayLike, noise: float) -> Cut:
    """`box` içindeki insanı keser. `noise`, boş zemindeki farkların standart sapmasıdır."""
    box = np.asarray(box, float)
    return Cut(box, difference, silhouette(difference, box, noise), scene)


def silhouette(difference: np.ndarray, box: ArrayLike, noise: float) -> np.ndarray:
    """İnsanın kapladığı pikseller.

    Zeminle aynı sıcaklıktaki giysi farkta görünmez ve siluette delik açar. Delikler kapatılır;
    gövdenin ortası her zaman insan sayılır.
    """
    x, y, width, height = np.asarray(box, float)
    body = np.zeros(SHAPE, bool)
    around = region(box, margin(height))
    smooth = ndimage.gaussian_filter(difference[around], 0.7)
    rows, columns = (axis + 0.5 for axis in np.mgrid[around])
    across, down = (columns - x - width / 2) / width, (rows - y - height / 2) / height
    core = (across / 0.25) ** 2 + (down / 0.4) ** 2 <= 1
    warm = np.abs(smooth) > max(3 * noise, 5)
    reach = max(1, round(0.06 * height))
    grid = np.hypot(*np.mgrid[-reach : reach + 1, -reach : reach + 1]) <= reach
    padded = np.pad(warm | core, reach)  # kapatma işlemi kenardaki pikselleri silmesin
    closed = ndimage.binary_closing(padded, grid)[reach:-reach, reach:-reach]
    parts, _ = ndimage.label(ndimage.binary_fill_holes(closed))
    body[around] = np.isin(parts, np.unique(parts[core])) & (parts > 0)
    return body


def stand(target: ArrayLike, person: ArrayLike, ground: Ground, seen: np.ndarray) -> Spot:
    """`person` kutusundaki insan, `target` etiketinin gösterdiği yerde nasıl durur?

    Etiket insanın yalnız görünen kısmını çevreler. Boyu beklenenden kısaysa bacaklar bir şeyin
    arkasındadır: insan tam boyunda konur, etiketin bittiği satırda kesilir. Yanı direğe ya da
    görüntünün kenarına değiyorsa taşan kısım o yana verilir.
    """
    x, y, width, height = np.asarray(target, float)
    full = full_height(target, ground)
    wide = person[2] * full / person[3]
    left = x + (width - wide) / 2
    if wide > width:
        middle = seen[min(int(y + height / 2), SHAPE[0] - 1)]
        blocked = np.concatenate([[True], middle == 0, [True]])  # iki uç görüntünün kenarı
        reach = int(EDGE) + 1
        first, last = int(np.floor(x)) + 1, int(np.ceil(x + width))
        if blocked[max(first - reach, 0) : first].any():
            left = x + width - wide
        elif blocked[last + 1 : last + 1 + reach].any():
            left = x
    whole = np.array([left, y, wide, full])
    floor = y + height if full > height else np.inf
    return Spot(whole, floor, shown_part(whole, floor, seen))


def full_height(target: ArrayLike, ground: Ground) -> float:
    """Etiketteki insanın, gizlenen bacaklarıyla birlikte boyu."""
    x, y, width, height = np.asarray(target, float)
    expected = float(ground.height_under(y, x + width / 2))
    return height if height >= FULL_SHARE * expected else expected


def visible(spot: Spot, box: ArrayLike) -> bool:
    """Konan insanın `box` içinde kalması gereken kısmının en az yarısı görünüyor mu?"""
    return bool(np.prod(spot.shown[2:]) >= HALF * np.prod(np.asarray(box, float)[2:]))


def shown_part(whole: ArrayLike, floor: float, seen: np.ndarray) -> np.ndarray:
    """Gövdenin direğin, zemindeki engelin ve görüntünün dışında kalan kısmını çevreleyen kutu.

    Halatlar çok ince olduğu için kutuyu daraltmaz. Hiçbir yeri görünmüyorsa kutunun boyu sıfırdır.
    """
    x, y, width, height = np.asarray(whole, float)
    low, high = np.array([x, y]), np.array([x + width, min(y + height, floor)])
    low, high = np.maximum(low, 0), np.minimum(high, SHAPE[::-1])
    if (high <= low).any():
        return np.array([*low, 0.0, 0.0])
    rows, columns = region([*low, *(high - low)])
    open_columns = columns.start + np.flatnonzero((seen[rows, columns] > 0).mean(axis=0) > 0.5)
    if not len(open_columns):
        return np.array([*low, 0.0, 0.0])
    low[0], high[0] = max(low[0], open_columns[0]), min(high[0], open_columns[-1] + 1)
    return np.array([*low, *np.maximum(high - low, 0)])


def erase(image: np.ndarray, scene: np.ndarray, box: ArrayLike) -> np.ndarray:
    """İnsanı kareden siler, yerine boş zemini koyar."""
    around = region(box, margin(np.asarray(box)[3]))
    blend = _window(box, np.mgrid[around] + 0.5)
    image = image.copy()
    image[around] += blend * (scene[around] - image[around])
    return image


def place(image: np.ndarray, person: Cut, spot: Spot, seen: np.ndarray, raw: bool) -> np.ndarray:
    """Kesilen insanı kareye koyar; direk ve halatlar önünde kalır.

    `raw` ise insanın kendi parlaklığı aynen taşınır, değilse zeminden farkı (Poisson yöntemi).
    """
    x, y, _, height = spot.whole
    scale = height / person.box[3]
    around = region(spot.whole, scale * margin(person.box[3]))
    if any(side.start >= side.stop for side in around):
        return image
    rows, columns = np.mgrid[around] + 0.5
    source = np.stack([(rows - y) / scale + person.box[1], (columns - x) / scale + person.box[0]])
    added = _carry(person.difference, person.box, source, scale, sharpen=True)
    if raw:
        body = np.clip(_carry(person.body.astype(float), person.box, source, scale), 0, 1)
        ground = _carry(person.scene, person.box, source, scale)
        added = added + body * (ground - image[around])
    visible = seen[around] * np.clip(spot.floor - rows + 0.5, 0, 1)
    image = image.copy()
    image[around] += visible * _window(person.box, source) * added
    return image


def _window(box: ArrayLike, points: np.ndarray) -> np.ndarray:
    """Kutuda ve payın ilk yarısında 1, payın sonunda 0 olan geçiş."""
    x, y, width, height = np.asarray(box, float)
    rows, columns = points
    outside = np.maximum.reduce([y - rows, rows - y - height, x - columns, columns - x - width])
    return np.clip(2 - 2 * outside / margin(height), 0, 1)


def _carry(
    values: np.ndarray, box: np.ndarray, source: np.ndarray, scale: float, sharpen: bool = False
) -> np.ndarray:
    """`values` dizisini `source` noktalarında okur; küçültürken araya düşen pikselleri de sayar.

    Uzaktaki gerçek insan, düz küçültülmüş olandan keskindir. Geri verilen keskinliğin miktarı
    hazırlık günlerinde, aynı insanın yakın ve uzak görüntüsü karşılaştırılarak bulundu.
    """
    near = region(box, margin(box[3]) + 8)
    patch = values[near].astype(float)
    if scale < 1:
        patch = ndimage.gaussian_filter(patch, 0.3 * np.sqrt(1 / scale**2 - 1), truncate=3)
    at = source - 0.5 - np.array([near[0].start, near[1].start])[:, None, None]
    carried = ndimage.map_coordinates(patch, at, order=3, mode="nearest")
    if sharpen and scale < 1:
        carried += (1 - scale) ** 2 * (carried - ndimage.gaussian_filter(carried, 1.0))
    return carried
