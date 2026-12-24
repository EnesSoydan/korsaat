"""Sahnenin değişmeyen yanları: boş zemin, insanın nerede kaç piksel göründüğü, öndeki engeller.

Hepsi karelerden ve etiketlerden ölçülür, modelin sonucu kullanılmaz. Kutular x, y, en, boy
sırasındadır; görüntüler (satır, sütun) dizisidir. Kurallar docs/tasarim.md dosyasında.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike
from scipy import ndimage

from korsaat.ltd import FRAME_SIZE

SHAPE = FRAME_SIZE[::-1]  # satır, sütun
SMALLEST = 4.0  # piksel; ufka yakın noktada beklenen boy sıfıra inmesin
BESIDE = (2.0, 3.0)  # piksel; halatın bittiği, hemen yanındaki şerit
FEWEST_LOOKS = 2  # zemini bundan az karede açılan piksel bilinmiyor sayılır


class Ground(NamedTuple):
    """Ayakta duran insanın görüntüdeki boyu, ayağının yerine göre: base + down * y + right * x.

    Düz bir zeminde boy, ayağın görüntüdeki yeriyle doğru orantılı değişir.
    """

    base: float
    down: float
    right: float

    def height_at(self, foot_x: ArrayLike, foot_y: ArrayLike) -> np.ndarray:
        height = self.base + self.down * np.asarray(foot_y) + self.right * np.asarray(foot_x)
        return np.maximum(height, SMALLEST)

    def height_under(self, head_y: ArrayLike, x: ArrayLike) -> np.ndarray:
        """Başı `head_y` satırında olan insanın boyu. Ayağı bir şeyin arkasında kalsa da bulunur."""
        height = self.base + self.down * np.asarray(head_y) + self.right * np.asarray(x)
        return np.maximum(height / (1 - self.down), SMALLEST)


class Cable(NamedTuple):
    """Kameranın hemen önündeki düz bir halat: iki satırda hangi sütundan geçtiği."""

    row: float
    column: float
    other_row: float
    other_column: float

    def distance(self) -> np.ndarray:
        """Her pikselin halatın ortasına yatay uzaklığı; soldakiler eksi."""
        rows, columns = np.indices(SHAPE)
        slope = (self.other_column - self.column) / (self.other_row - self.row)
        return columns - self.column - slope * (rows - self.row)


def fit_ground(boxes: ArrayLike) -> Ground:
    """Yürüyenlerin etiketlerinden zeminin eğimini bulur.

    Çocuk, oturan ya da yarısı görünen insan sonucu bozmasın diye hatanın karesi değil kendisi
    küçültülür.
    """
    x, y, width, height = np.asarray(boxes, float).T
    terms = np.column_stack([np.ones(len(height)), y + height, x + width / 2])
    weight = 1 / height
    for _ in range(50):
        solution = np.linalg.lstsq(terms * weight[:, None], height * weight, rcond=None)[0]
        expected = np.maximum(terms @ solution, SMALLEST)
        weight = 1 / (expected * np.sqrt(np.maximum(np.abs(height / expected - 1), 0.02)))
    return Ground(*solution.tolist())


def region(box: ArrayLike, margin: float = 0) -> tuple[slice, slice]:
    """Kutunun değdiği pikseller; çerçevenin dışına taşmaz."""
    x, y, width, height = np.asarray(box, float)
    rows = np.clip([np.floor(y - margin), np.ceil(y + height + margin)], 0, SHAPE[0])
    columns = np.clip([np.floor(x - margin), np.ceil(x + width + margin)], 0, SHAPE[1])
    return slice(*rows.astype(int)), slice(*columns.astype(int))


def person_area(boxes: ArrayLike) -> np.ndarray:
    """İnsanların bulunduğu pikseller. Etiket dar çizilmiş olabilir, çevresinden pay bırakılır."""
    area = np.zeros(SHAPE, bool)
    for box in np.asarray(boxes, float).reshape(-1, 4):
        area[region(box, max(2.0, 0.12 * box[3]))] = True
    return area


def known_ground(hidden: np.ndarray) -> np.ndarray:
    """Bir klipte zemini yeterince karede görülen pikseller."""
    return (~hidden).sum(axis=0) >= FEWEST_LOOKS


def empty_scene(frames: np.ndarray, hidden: np.ndarray) -> np.ndarray:
    """Bir klibin insansız hali.

    `hidden`, her karede insanların örttüğü piksellerdir. Kalan karelerin ortancası alınır; zemini
    bilinmeyen piksel, en yakın bilinen pikselin değerini alır.
    """
    looks = (~hidden).sum(axis=0)
    ordered = np.sort(np.where(hidden, np.inf, frames), axis=0)
    middle = np.stack([np.maximum(looks - 1, 0) // 2, looks // 2])
    scene = np.take_along_axis(ordered, middle, axis=0).mean(axis=0)
    unknown = ~known_ground(hidden)
    nearest = ndimage.distance_transform_edt(unknown, return_distances=False, return_indices=True)
    return scene[tuple(nearest)]


def seen_beside(
    cable: Cable, shown: np.ndarray, passes: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """İnsanın yüzde kaçı halatın ardından görünüyor: halata uzaklık ve o uzaklıktaki görünme payı.

    `passes` her pikselin arkasından kaç kez insan geçtiği, `shown` bunların görünme paylarının
    toplamıdır. Sonuç, halatın hemen yanındaki açık şeride göre verilir.
    """
    rows = np.indices(SHAPE)[0]
    first, last = sorted((cable.row, cable.other_row))
    there = (rows >= first) & (rows <= last)
    distance = cable.distance()
    beside = there & (np.abs(distance) >= BESIDE[0]) & (np.abs(distance) < BESIDE[1])
    clear = shown[beside].sum() / passes[beside].sum()
    middles = np.arange(-2.0, 2.01, 0.5)
    shares = []
    for middle in middles:
        near = there & (np.abs(distance - middle) <= 0.25)
        shares.append(shown[near].sum() / max(passes[near].sum(), 1) / clear)
    return middles, np.clip(shares, 0.01, 1)  # sıfır yalnız direk içindir


def seen_map(
    pole: Sequence[tuple[float, float, float]],
    cables: Sequence[tuple[Cable, np.ndarray, np.ndarray]],
) -> np.ndarray:
    """Her pikselde, arkadan geçen insanın ne kadarı görünür: 1 hepsi, 0 hiçbiri.

    `pole` satır satır direğin sol ve sağ kenarıdır; arkasında hiçbir şey görünmez. `cables`
    halatlar ve her birinin `seen_beside` sonucudur.
    """
    seen = np.ones(SHAPE)
    for cable, middles, shares in cables:
        seen *= np.interp(cable.distance(), middles, shares, left=1, right=1)
    rows, columns = np.indices(SHAPE)
    at, left, right = np.array(pole, float).T
    seen[(columns >= np.interp(rows, at, left)) & (columns <= np.interp(rows, at, right))] = 0
    return seen
