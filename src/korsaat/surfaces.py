"""Sahnenin yüzeyleri: hangi piksel yol, hangisi su, duvar ya da direk?

Kamera sabit olduğu için her pikselin günün her saatinde ne kadar sıcak göründüğü bilinir. Aynı
malzeme aynı şekilde ısınıp soğur; ısınma eğrisi benzeyen pikseller aynı yüzey sayılır. Elle
çizilmiş maske ya da eğitilmiş model kullanılmaz.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from scipy import ndimage
from scipy.cluster.vq import kmeans2

from korsaat.placement import HALF
from korsaat.scene import SHAPE, Ground
from korsaat.scene_map import CELL, COLUMNS, ROWS

COMPONENTS = 6  # eğrinin kısaltıldığı sayı; bilginin yaklaşık %98'ini taşıyor
ACROSS = (-0.1, -0.05, 0.0, 0.05, 0.1)  # gövdenin ortasında bakılan sütunlar, boyun payı olarak


def relative_warmth(scene: np.ndarray) -> np.ndarray:
    """Her piksel, görüntünün geri kalanına göre ne kadar sıcak görünüyor?

    Kamera parlaklığını kendisi ayarladığı için gri seviyeler kareler arasında karşılaştırılamaz.
    """
    low, middle, high = np.percentile(scene, (25, 50, 75))
    return (scene - middle) / max(high - low, 1)


def group_surfaces(curves: np.ndarray, groups: int, smooth: int = 0, seed: int = 1) -> np.ndarray:
    """Isınma eğrisi benzeyen pikselleri `groups` yüzeye ayırır; her piksele yüzey numarası verir.

    `curves` (saatler, satır, sütun) dizisidir. Eğriler önce kısaltılır (PCA), sonra birbirine
    yakın olanlar toplanır (k-means). `smooth` verilirse piksel, o genişlikteki çevresinde en çok
    görülen yüzeye katılır.
    """
    points = curves.reshape(len(curves), -1).T
    points = (points - points.mean(axis=0)) / points.std(axis=0)
    left, sizes, _ = np.linalg.svd(points, full_matrices=False)
    short = left[:, :COMPONENTS] * sizes[:COMPONENTS]
    _, surface = kmeans2(short, groups, seed=seed, minit="++", iter=50)
    surface = surface.reshape(curves.shape[1:])
    if smooth:
        around = [ndimage.uniform_filter(1.0 * (surface == one), smooth) for one in range(groups)]
        surface = np.argmax(around, axis=0)
    return surface


def road_surfaces(surface: np.ndarray, feet: ArrayLike) -> np.ndarray:
    """Yol sayılan yüzeyler: ayakların, kapladıkları alana göre beklenenden sık bastıkları.

    `feet` satırları ayağın x ve y yeridir, piksel.
    """
    x, y = np.asarray(feet, float).T
    column = np.clip(x, 0, SHAPE[1] - 1).astype(int)
    row = np.clip(y - 1, 0, SHAPE[0] - 1).astype(int)  # kutu, ayağın bastığı satırın altında biter
    size = np.bincount(surface.ravel())
    steps = np.bincount(surface[row, column], minlength=len(size))
    return np.flatnonzero(steps / steps.sum() > size / size.sum())


def hidden_height(surface: np.ndarray, road: ArrayLike, ground: Ground) -> np.ndarray:
    """Her noktada duran insanın ayağından yukarı kaç pikseli örtülür?

    Alt ucu insanın ayağından aşağıda kalan bir yüzey insanın önündedir. Ayağın düştüğü pikselin
    yüzeyi yolsa insanı örten bir şey yoktur; değilse o yüzeyin üst ucuna kadar örtülür.
    """
    rows, columns = np.indices(SHAPE)
    top = np.zeros(SHAPE, int)
    for row in range(1, SHAPE[0]):
        same = surface[row] == surface[row - 1]
        top[row] = np.where(same, top[row - 1], row)
    covered = np.where(np.isin(surface, road), 0, rows + 1 - top)
    height = ground.height_at(columns + 0.5, rows + 1)
    beside = [np.clip(columns + part * height, 0, SHAPE[1] - 1).astype(int) for part in ACROSS]
    return np.median([covered[rows, column] for column in beside], axis=0)


def hidden_points(covered: np.ndarray, ground: Ground, short: float) -> tuple[np.ndarray, ...]:
    """Hücre hücre, insanın durabileceği nokta sayısı ve bunların kaçında boyu eksik göründüğü.

    İnsan, görünen kısmının bittiği hücrede sayılır. Yarısından azının göründüğü noktalar atılır;
    görünen boyu beklenenin `short` payından azsa eksik sayılır.
    """
    rows, columns = np.indices(SHAPE)
    shown = 1 - covered / ground.height_at(columns + 0.5, rows + 1)
    bottom = np.minimum((rows + 1 - covered) // CELL, ROWS - 1).astype(int)
    cell, stands = bottom * COLUMNS + columns // CELL, shown >= HALF
    points = np.bincount(cell[stands], minlength=ROWS * COLUMNS)
    return points, np.bincount(cell[stands & (shown < short)], minlength=ROWS * COLUMNS)
