"""İkinci bakış: haritanın gösterdiği yer büyütülür, aynı modele bir daha gösterilir.

Uzaktaki insan karede yalnız birkaç pikseldir. Karenin o parçası kesilip büyütülünce model ona daha
çok pikselle bakar. Parçanın yerini harita söyler: pencere, kaçan insanların toplandığı yere konur.
Sonra iki bakışın kutuları birleştirilir. Kurallar ve nedenleri docs/tasarim.md dosyasında.

Bir karenin kutuları bir dizidir; satırları x1, y1, x2, y2, güven.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from korsaat.ltd import FRAME_SIZE
from korsaat.recall import iou

SMALL = 15  # piksel; yalnız boyu bundan kısa olan insanda ikinci bakış da söz sahibidir
SAME_PERSON = 0.4  # iki bakışın kutuları en az bu kadar örtüşüyorsa aynı insandır
DUPLICATE = 0.5  # daha güvenli bir kutuyla bundan çok örtüşen kutu elenir
EDGE = 2  # piksel; pencerenin kenarına bundan yakın kutuda insan kesilmiş olabilir


class Window(NamedTuple):
    """Karenin büyütülen parçası, piksel."""

    left: int
    top: int
    width: int = 288
    height: int = 96


def choose_window(missed: ArrayLike) -> Window:
    """Kaçan insanların ortancası ortasına gelen pencere; kareden taşacaksa içeri kayar.

    İnsanların kutuları x, y, en, boy sırasındadır.
    """
    x, y, width, height = np.asarray(missed, float).reshape(-1, 4).T
    middle = np.median(x + width / 2), np.median(y + height / 2)
    sides = Window(0, 0)[2:]
    left, top = (
        int(np.clip(round(center - side / 2), 0, whole - side))
        for center, side, whole in zip(middle, sides, FRAME_SIZE, strict=True)
    )
    return Window(left, top)


def inside(boxes: np.ndarray, window: Window) -> np.ndarray:
    """Bütünüyle pencerede kalan kutular.

    Pencerenin kenarına değen kutu dışarıda sayılır. Kenar karenin de kenarıysa insanı kesen
    pencere değildir, kutu içeride kalır.
    """
    left, top, width, height = window
    right, bottom = left + width, top + height
    kept = np.ones(len(boxes), bool)
    if left > 0:
        kept &= boxes[:, 0] > left + EDGE
    if top > 0:
        kept &= boxes[:, 1] > top + EDGE
    if right < FRAME_SIZE[0]:
        kept &= boxes[:, 2] < right - EDGE
    if bottom < FRAME_SIZE[1]:
        kept &= boxes[:, 3] < bottom - EDGE
    return kept


def join(first: np.ndarray, second: np.ndarray, window: Window) -> np.ndarray:
    """Bir karede iki bakışın kutularını birleştirir.

    Kısa görünen insanda güven iki bakışın ortalamasıdır, görmeyen bakış sıfır sayılır; kutu daha
    güvenli bakıştan alınır. Uzun görünende ve pencerenin dışında birinci bakış geçerlidir.
    """
    here = inside(first, window)
    outside, first = first[~here], _by_score(first[here])
    second = second[inside(second, window)]
    partner = _partners(first, second)

    paired = partner >= 0
    again = np.zeros_like(first)
    again[paired] = second[partner[paired]]
    together = np.where(again[:, 4:] > first[:, 4:], again, first)
    together[:, 4] = (first[:, 4] + again[:, 4]) / 2
    together = np.where(_short(first)[:, None], together, first)

    new = np.delete(second, partner[paired], axis=0)
    new = new[_short(new)]
    new[:, 4] /= 2
    return np.concatenate([outside, _without_duplicates(np.concatenate([together, new]))])


def _partners(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Birinci bakıştaki her kutunun ikinci bakıştaki eşi; yoksa -1. Bir kutu tek kişiye eştir."""
    partner = np.full(len(first), -1)
    if not len(second):
        return partner
    shared = iou(first[:, :4].astype(float), second[:, :4].astype(float))
    for place, row in enumerate(shared):
        best = row.argmax()
        if row[best] >= SAME_PERSON:
            partner[place] = best
            shared[:, best] = 0
    return partner


def _without_duplicates(boxes: np.ndarray) -> np.ndarray:
    """Üst üste binen kutulardan en güvenlisini bırakır; adı NMS."""
    boxes = _by_score(boxes)
    covers = iou(boxes[:, :4].astype(float), boxes[:, :4].astype(float)) > DUPLICATE
    kept: list[int] = []
    for place, row in enumerate(covers):
        if not row[kept].any():
            kept.append(place)
    return boxes[kept]


def _by_score(boxes: np.ndarray) -> np.ndarray:
    return boxes[np.argsort(-boxes[:, 4], kind="stable")]


def _short(boxes: np.ndarray) -> np.ndarray:
    return boxes[:, 3] - boxes[:, 1] < SMALL
