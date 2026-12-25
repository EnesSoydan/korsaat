"""Kör nokta haritası: kamera, sahnenin neresinde insanların yüzde kaçını buluyor?

Görüntü 24 piksellik hücrelere bölünür, insan ayağının bastığı hücrede sayılır. Harita günlerin bir
yarısından çıkarılır, öteki yarısında sınanır; orada, yeri bilmeyip yalnız uzaklığa bakan bir
tahminle de yarışır. Kurallar ve nedenleri docs/tasarim.md dosyasında.

Girdi dizilerinde her etiketli insan bir elemandır: hangi gün, günlerin hangi yarısı, hangi hücre,
görüntüde kaç piksel boyunda, bulundu mu.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import norm

from korsaat.ltd import FRAME_SIZE
from korsaat.recall import enters_gate
from korsaat.stats import (
    MIN_GROUPS,
    Interval,
    day_bootstrap,
    rate_interval,
    resample_days,
    spearman,
    widen,
)

CELL = 24  # piksel
COLUMNS, ROWS = FRAME_SIZE[0] // CELL, FRAME_SIZE[1] // CELL
WARM = 10  # derece; bunun altındaki günler soğuk haritaya girer
HEIGHT_GROUPS = 20
WORST_SHARE = 5  # hücrelerin beşte biri
CONFIDENCE = 0.975  # aynı veriye yeniden bakılıyor
RARE_CELLS = np.array(  # yolun çevresinde, haritaya girecek kadar geçilmemiş hücreler
    [
        row * COLUMNS + column
        for row, columns in (
            (3, (7, 8, 9)),
            (4, (1, 11, 12)),
            (5, (1, 15)),
            (6, (14, 15)),
            (7, (3, 4, 15)),
            (8, (4, 5)),
            (9, (5, 7)),
            (10, (5, 6, 7)),
        )
        for column in columns
    ]
)


class Exam(NamedTuple):
    """Haritanın sınavı: ölçülen oranların sırasını ne kadar biliyor?"""

    agreement: Interval  # haritanın sıralama uyumu
    distance: Interval  # yalnız uzaklığa bakan tahminin sıralama uyumu
    gain: Interval  # ikisinin farkı


def foot_cell(boxes: ArrayLike) -> np.ndarray:
    """İnsanın ayağının bastığı hücre; numaralar sol üstten başlar, satır satır ilerler.

    Kutular x, y, en, boy sırasındadır. Görüntünün kenarına değen kutu son hücrede kalır.
    """
    x, y, width, height = np.asarray(boxes, float).reshape(-1, 4).T
    column = np.clip((x + width / 2) // CELL, 0, COLUMNS - 1)
    row = np.clip((y + height) // CELL, 0, ROWS - 1)
    return (row * COLUMNS + column).astype(int)


def cell_centers(cells: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """Hücrelerin ortası: x ve y, piksel."""
    row, column = np.divmod(np.asarray(cells), COLUMNS)
    return (column + 0.5) * CELL, (row + 0.5) * CELL


def map_cells(cells: ArrayLike, days: ArrayLike, parts: ArrayLike) -> np.ndarray:
    """Haritaya giren hücreler: `parts` gruplarının her birinde yeterince ayrı günde insan geçen."""
    _, day = np.unique(np.asarray(days), return_inverse=True)
    _, part = np.unique(np.asarray(parts), return_inverse=True)
    visited = np.zeros((part.max() + 1, ROWS * COLUMNS, day.max() + 1), bool)
    visited[part, np.asarray(cells), day] = True
    return np.flatnonzero((visited.sum(axis=2) >= MIN_GROUPS).all(axis=0))


def frames_with_people_in(
    cells: ArrayLike, person_frame: ArrayLike, boxes: ArrayLike
) -> np.ndarray:
    """Verilen hücrelerden birinde, ölçüme giren bir insanın durduğu kareler."""
    there = enters_gate(person_frame, boxes) & np.isin(foot_cell(boxes), cells)
    return np.unique(np.asarray(person_frame)[there])


def measured_cells(
    cells: ArrayLike, days: ArrayLike, halves: ArrayLike, warm: ArrayLike, found: ArrayLike
) -> dict[int, tuple[Interval, Interval]]:
    """Haritanın gün kuralını sağlayan hücrelerin soğuk ve sıcak havadaki yakalama oranı."""
    cells, days, halves, warm, found = map(np.asarray, (cells, days, halves, warm, found))
    _, half = np.unique(halves, return_inverse=True)
    rates = {}
    for cell in map_cells(cells, days, 2 * half + warm):
        parts = [(cells == cell) & (warm == hot) for hot in (False, True)]
        rates[int(cell)] = tuple(cell_rate(days[here], found[here]) for here in parts)
    return rates


def rate_of_height(heights: ArrayLike, halves: ArrayLike, found: ArrayLike) -> np.ndarray:
    """Her insan için, aynı yarıda onunla aynı boyda görünenlerin bulunma oranı.

    Haritanın yarıştığı tahmin budur: uzaklığı bilir, yeri bilmez.
    """
    return guess_from_height(heights, halves, (heights, halves, found))


def guess_from_height(
    heights: ArrayLike, halves: ArrayLike, known: tuple[ArrayLike, ArrayLike, ArrayLike]
) -> np.ndarray:
    """Her insan için, `known` insanlarından aynı yarıda onunla aynı boyda görünenlerin oranı.

    `known` ölçülmüş insanların boyu, yarısı ve bulunup bulunmadığıdır.
    """
    known_heights, known_halves, found = map(np.asarray, known)
    limits = np.quantile(known_heights, np.arange(1, HEIGHT_GROUPS) / HEIGHT_GROUPS)
    names = np.unique(known_halves)

    def group(height: ArrayLike, half: ArrayLike) -> np.ndarray:
        return np.searchsorted(names, half) * HEIGHT_GROUPS + np.digitize(height, limits)

    places, size = group(known_heights, known_halves), len(names) * HEIGHT_GROUPS
    hits = np.bincount(places, found.astype(float), size)
    return (hits / np.maximum(np.bincount(places, minlength=size), 1))[group(heights, halves)]


def examine(
    days: ArrayLike,
    halves: ArrayLike,
    cells: ArrayLike,
    heights: ArrayLike,
    found: ArrayLike,
    on_map: np.ndarray,
    seed: int = 0,
    draws: int | None = None,
) -> Exam:
    """Bir yarının haritasını öteki yarıda ölçülen oranlarla karşılaştırır.

    Yalnız `on_map` hücreleri sıralanır. Ötekilerden geçenler boy gruplarının oranına katılır.
    """
    days, halves, cells = np.asarray(days), np.asarray(halves), np.asarray(cells)
    found = np.asarray(found, float)
    expected = rate_of_height(heights, halves, found)
    tables = []
    for half in np.unique(halves):
        here = (halves == half) & np.isin(cells, on_map)
        place = np.searchsorted(on_map, cells[here])
        tables.append(_day_table(days[here], place, len(on_map), found[here], expected[here]))
    if len(tables) != 2:
        raise ValueError(f"Günler iki yarıya ayrılmalı, {len(tables)} grup var.")
    (seen, guess), (other_seen, other_guess) = (
        _cell_rates(table, 2 * seed + turn, draws) for turn, table in enumerate(tables)
    )
    whole = spearman(seen, other_seen, axis=-1)
    distance = (spearman(guess, other_seen, axis=-1) + spearman(other_guess, seen, axis=-1)) / 2
    fewest = min(map(len, tables))
    return Exam(
        _correlation(whole, fewest),
        _correlation(distance, fewest),
        _around(whole - distance, fewest),
    )


def compare_maps(
    real: tuple[ArrayLike, ArrayLike, ArrayLike, ArrayLike],
    placed: tuple[ArrayLike, ArrayLike, ArrayLike],
    on_map: np.ndarray,
    seed: int = 0,
    draws: int | None = None,
    guess: ArrayLike | None = None,
) -> Exam:
    """Yerleştirilen insanların haritasını, gerçek insanlarla ölçülen haritayla karşılaştırır.

    `real` gerçek insanların günü, hücresi, boyu ve bulunup bulunmadığı; `placed` konanların günü,
    hücresi ve bulunup bulunmadığıdır. İkisi aynı günlerden geldiği için günler birlikte çekilir.
    Uzaklığa bakan tahmin etiketteki boyları kullanır; `guess` verilirse onun yerine hücre başına
    verilen o notları kullanır.
    """
    days, cells, heights, found = map(np.asarray, real)
    placed_days, placed_cells, placed_found = map(np.asarray, placed)
    expected = rate_of_height(heights, np.zeros(len(days)), found)
    names = np.unique(np.concatenate([days, placed_days]))
    tables = []
    for day, cell, columns in (
        (days, cells, (found, expected, np.ones(len(days)))),
        (placed_days, placed_cells, (placed_found, np.ones(len(placed_days)))),
    ):
        here = np.isin(cell, on_map)
        at = np.searchsorted(names, day[here]), np.searchsorted(on_map, cell[here])
        inside = [np.asarray(column, float)[here] for column in columns]
        tables.append(_table(*at, (len(names), len(on_map)), inside))
    total = _resampled(np.concatenate(tables, axis=-1), seed, draws)
    seen, by_height = np.moveaxis(_rates(total[..., :2], total[..., 2:3]), -1, 0)
    own = _rates(total[..., 3], total[..., 4])
    rival = by_height if guess is None else np.broadcast_to(np.asarray(guess, float), seen.shape)
    whole, distance = spearman(own, seen, axis=-1), spearman(rival, seen, axis=-1)
    return Exam(
        _correlation(whole, len(names)),
        _correlation(distance, len(names)),
        _around(whole - distance, len(names)),
    )


def rank_people(
    real: tuple[ArrayLike, ArrayLike, ArrayLike, ArrayLike],
    placed: tuple[ArrayLike, ArrayLike, ArrayLike, ArrayLike],
    cells: np.ndarray,
    guess: ArrayLike,
    seed: int = 0,
    draws: int | None = None,
) -> Exam:
    """Haritaya hiç girmemiş hücrelerde sınav: harita kimin kaçacağını doğru sıralıyor mu?

    Aynı havadan biri bulunan, biri kaçan iki gerçek insan alınır. Kaçanın hücresine daha düşük not
    veren doğru bilmiştir, eşit not yarım sayılır; sonuç doğru bilinen çiftlerin payıdır (AUC).
    `real` ve `placed` insanların günü, havası (sıcak mı), hücresi ve bulunup bulunmadığıdır.
    `guess`, yalnız uzaklığa bakan tahminin hücrelere verdiği not.
    """
    people = [[np.asarray(column) for column in side] for side in (real, placed)]
    names = np.unique(np.concatenate([side[0] for side in people]))
    tables = []
    for days, warm, cell, found in people:
        here = np.isin(cell, cells)
        place = len(cells) * warm[here].astype(int) + np.searchsorted(cells, cell[here])
        hits, shape = found[here].astype(float), (len(names), 2 * len(cells))
        tables.append(_table(np.searchsorted(names, days[here]), place, shape, (hits, 1 - hits)))
    total = _resampled(np.concatenate(tables, axis=-1), seed, draws)
    by_weather = total.reshape(len(total), 2, len(cells), 4)
    found, missed, hits, misses = np.moveaxis(by_weather, -1, 0)
    own = _ranked_right(found, missed, _rates(hits, hits + misses))
    rival = _ranked_right(found, missed, np.broadcast_to(np.asarray(guess, float), found.shape))
    seen_days = len(np.unique(people[0][0][np.isin(people[0][2], cells)]))
    return Exam(*(_around(values, seen_days) for values in (own, rival, own - rival)))


def weakest_cells(cells: ArrayLike, values: ArrayLike) -> np.ndarray:
    """Ortalaması en düşük olan beşte bir hücre, en düşükten başlayarak."""
    names, place = np.unique(np.asarray(cells), return_inverse=True)
    mean = np.bincount(place, np.asarray(values, float)) / np.bincount(place)
    return names[np.argsort(mean, kind="stable")[: round(len(names) / WORST_SHARE)]]


def worst_elsewhere(halves: ArrayLike, cells: ArrayLike, values: ArrayLike) -> np.ndarray:
    """Hücresi, günlerin öteki yarısında en düşük ortalamalı beşte birde kalan insanlar.

    Kötü yer aynı günlerde hem seçilip hem ölçülseydi olduğundan kötü görünürdü.
    """
    halves, cells, values = np.asarray(halves), np.asarray(cells), np.asarray(values, float)
    chosen = np.zeros(len(cells), bool)
    for half in np.unique(halves):
        other = halves != half
        chosen |= ~other & np.isin(cells, weakest_cells(cells[other], values[other]))
    return chosen


def mean_by_day(days: ArrayLike, values: ArrayLike, seed: int = 0) -> Interval:
    """İnsanlar üzerinden ortalama; %95 aralığı günler yeniden çekilerek bulunur."""
    _, day = np.unique(np.asarray(days), return_inverse=True)
    counts = np.stack([np.bincount(day, np.asarray(values, float)), np.bincount(day)], axis=-1)
    return day_bootstrap(counts, lambda total: total[..., 0] / total[..., 1], seed=seed)


def cell_rate(days: ArrayLike, found: ArrayLike, seed: int = 0) -> Interval:
    """Bir hücrenin yakalama oranı.

    Hiç kimse kaçmadıysa günleri yeniden çekmek hep aynı sonucu verir ve oran kesinmiş gibi görünür.
    O zaman her gün tek bir deneme sayılır.
    """
    rate = mean_by_day(days, found, seed)
    if rate.low < rate.high:
        return rate
    trials = len(np.unique(np.asarray(days)))
    return rate_interval(round(rate.value * trials), trials)


def _day_table(
    days: np.ndarray, place: np.ndarray, cells: int, found: np.ndarray, expected: np.ndarray
) -> np.ndarray:
    """(gün, hücre, [bulunan, boydan beklenen, görülen]) toplamları."""
    _, day = np.unique(days, return_inverse=True)
    return _table(day, place, (day.max() + 1, cells), (found, expected, np.ones(len(day))))


def _table(
    day: np.ndarray, place: np.ndarray, shape: tuple[int, int], columns: Sequence[np.ndarray]
) -> np.ndarray:
    """Sütunların gün ve hücreye göre toplamı."""
    at = np.ravel_multi_index((day, place), shape)
    return np.stack([np.bincount(at, c, np.prod(shape)).reshape(shape) for c in columns], axis=-1)


def _cell_rates(table: np.ndarray, seed: int, draws: int | None) -> tuple[np.ndarray, np.ndarray]:
    """Hücrelerin ölçülen ve boydan beklenen oranları."""
    total = _resampled(table, seed, draws)
    rates = _rates(total[..., :2], total[..., 2:])
    return rates[..., 0], rates[..., 1]


def _resampled(table: np.ndarray, seed: int, draws: int | None) -> np.ndarray:
    """İlk satır kayıttaki günlerin, ötekiler yeniden çekilen günlerin toplamı."""
    return np.concatenate([table.sum(axis=0, keepdims=True), resample_days(table, seed, draws)])


def _rates(hits: np.ndarray, trials: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore"):  # hiç günü çekilmeyen hücre: 0/0
        rates = hits / trials
    return np.where(np.isnan(rates), rates[0], rates)


def _ranked_right(found: np.ndarray, missed: np.ndarray, notes: np.ndarray) -> np.ndarray:
    """(çekiliş, hava, hücre) sayıları ve notlarından, doğru sıralanan çiftlerin payı."""
    ahead = (np.sign(notes[..., :, None] - notes[..., None, :]) + 1) / 2
    pairs = found[..., :, None] * missed[..., None, :]
    return (ahead * pairs).sum(axis=(1, 2, 3)) / pairs.sum(axis=(1, 2, 3))


def _around(values: np.ndarray, days: int) -> Interval:
    """İlk değerin çevresinde, ötekilerin oynadığı kadar pay bırakan aralık.

    Günleri yeniden çekmek iki yarıya da fazladan gürültü ekler ve uyumu olduğundan düşük gösterir.
    Bu yüzden çekilişlerin nerede toplandığına değil, yalnız ne kadar oynadığına bakılır.
    """
    margin = values[1:].std() * widen(norm.isf((1 - CONFIDENCE) / 2), days)
    return Interval(float(values[0]), float(values[0] - margin), float(values[0] + margin))


def _correlation(values: np.ndarray, days: int) -> Interval:
    """`_around` ile aynı, ama aralık -1 ile 1 arasında kalır (Fisher dönüşümü)."""
    stretched = np.arctanh(np.clip(values, -0.9999, 0.9999))
    return Interval(*(float(np.tanh(end)) for end in _around(stretched, days)))
