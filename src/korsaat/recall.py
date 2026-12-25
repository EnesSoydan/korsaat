"""Saat başına yakalama oranı ve saatler arasındaki fark.

Girdi dizilerinde her etiketli insan bir elemandır: hangi gün, hangi saat, hangi boy grubu, bulundu
mu. Uzaktaki küçük insanı bulmak her saatte daha zordur; bir saatte uzaktan geçen daha çoksa o saat
haksız yere kötü görünür. Bu yüzden saatler aynı boydaki insanlar üzerinden karşılaştırılır.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from korsaat.stats import MIN_GROUPS, Interval, day_bootstrap, resample_days, widen

HOURS = 24
MIN_IOU = 0.5
MIN_SCORE = 0.25  # modelin kutuya güveni; her saatte aynı eşik
MIN_HEIGHT = 8  # piksel; daha kısa görünen insan birkaç noktadan ibaret
MAX_COVERED = 0.1
SIZE_LIMITS = (15, 24)  # piksel; kapı ölçümüne giren insanları sayıca üç eşit gruba böler


class HourGap(NamedTuple):
    best: int
    worst: int
    gap: Interval


def found_people(
    truth: ArrayLike, boxes: ArrayLike, scores: ArrayLike, min_iou: float = MIN_IOU
) -> np.ndarray:
    """Bir karedeki her etiketli insan için, üstüne oturan bir tahmin olup olmadığı."""
    people = np.asarray(truth, float).reshape(-1, 4)
    return np.isin(np.arange(len(people)), matched_people(people, boxes, scores, min_iou))


def matched_people(
    truth: ArrayLike, boxes: ArrayLike, scores: ArrayLike, min_iou: float = MIN_IOU
) -> np.ndarray:
    """Bir karedeki her tahminin üstüne oturduğu insanın sırası; kimseye oturmuyorsa -1.

    Kutular x1, y1, x2, y2 sırasındadır. Tahminler güven sırasıyla dağıtılır ve her biri en çok bir
    insanı karşılar; yoksa kalabalıkta tek kutu herkesi bulmuş görünürdü.
    """
    people = np.asarray(truth, float).reshape(-1, 4)
    guesses = np.asarray(boxes, float).reshape(-1, 4)
    matched = np.full(len(guesses), -1)
    if not len(people):
        return matched
    overlap = iou(guesses, people)
    for guess in np.argsort(-np.asarray(scores, float), kind="stable"):
        person = overlap[guess].argmax()
        if overlap[guess, person] >= min_iou:
            matched[guess] = person
            overlap[:, person] = 0  # bulunan insan başka kutuya sayılmaz
    return matched


def compare_frames(
    person_frame: ArrayLike, people: ArrayLike, guesses: Sequence[np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    """Her insanın bulunup bulunmadığı ve her karede kaç kutunun boşa çizildiği."""
    scores = frame_scores(person_frame, people, guesses)
    alarms = scores.alarm_frame[scores.alarm >= MIN_SCORE]
    return scores.person >= MIN_SCORE, np.bincount(alarms, minlength=len(guesses))


class FrameScores(NamedTuple):
    """Etiketlerle tahminlerin karşılaştırması, daha bir güven eşiği seçilmeden."""

    person: np.ndarray  # her insanı bulan kutunun güveni; bulan yoksa 0
    alarm: np.ndarray  # boşa çizilen her kutunun güveni
    alarm_frame: np.ndarray  # karesi
    alarm_box: np.ndarray  # ve köşeleri


def frame_scores(
    person_frame: ArrayLike, people: ArrayLike, guesses: Sequence[np.ndarray]
) -> FrameScores:
    """Etiketlerle tahminleri kare kare karşılaştırır.

    İnsanların kutuları x, y, en, boy sırasındadır. Tahminler kare başına bir dizidir; satırları x1,
    y1, x2, y2, güven. Kapı ölçümüne girmeyen bir insanı bulan kutu boşa çizilmiş sayılmaz.

    Kutular güven sırasıyla dağıtıldığı için düşük güvenli bir kutu ötekilerin eşleşmesini
    değiştirmez. Bu yüzden eşik sonradan seçilebilir: eşiği geçemeyen kutu hiç çizilmemiş gibidir.
    """
    person_frame, people = np.asarray(person_frame), np.asarray(people, float)
    if (np.diff(person_frame) < 0).any():
        raise ValueError("İnsanlar kare sırasında değil.")
    corners = np.hstack([people[:, :2], people[:, :2] + people[:, 2:]])
    starts = np.searchsorted(person_frame, np.arange(len(guesses) + 1))
    person, alarms = np.zeros(len(people)), []
    for start, end, drawn in zip(starts[:-1], starts[1:], guesses, strict=True):
        matched = matched_people(corners[start:end], drawn[:, :4], drawn[:, 4])
        hit = matched >= 0
        person[start + matched[hit]] = drawn[hit, 4]
        alarms.append(drawn[~hit].astype(float))
    alarm_frame = np.repeat(np.arange(len(guesses)), [len(alarm) for alarm in alarms])
    alarm = np.concatenate(alarms)
    return FrameScores(person, alarm[:, 4], alarm_frame, alarm[:, :4])


def enters_gate(frames: ArrayLike, boxes: ArrayLike) -> np.ndarray:
    """Kapı ölçümüne giren insanlar: seçilebilecek kadar büyük olan ve kalabalıkta kaybolmayan.

    Kutular x, y, en, boy sırasındadır. Dışarıda kalanlar ayrı raporlanır.
    """
    return (np.asarray(boxes, float)[:, 3] >= MIN_HEIGHT) & ~crowded(frames, boxes)


def crowded(frames: ArrayLike, boxes: ArrayLike) -> np.ndarray:
    """Kutusunun %10'undan fazlası aynı karedeki başka bir insanın kutusuyla örtüşenler."""
    frames, boxes = np.asarray(frames), np.asarray(boxes, float)
    corners = np.hstack([boxes[:, :2], boxes[:, :2] + boxes[:, 2:]])
    order = np.argsort(frames, kind="stable")
    covered = np.zeros(len(boxes))
    for together in np.split(order, np.flatnonzero(np.diff(frames[order])) + 1):
        shared = _shared(corners[together], corners[together])
        own = shared.diagonal().copy()
        np.fill_diagonal(shared, 0)
        covered[together] = shared.max(axis=1, initial=0) / own
    return covered > MAX_COVERED


def size_group(boxes: ArrayLike) -> np.ndarray:
    """Kutu boyuna göre uzak (0), orta (1) ve yakın (2) insanlar."""
    return np.digitize(np.asarray(boxes, float)[:, 3], SIZE_LIMITS)


def rate_by_hour(
    days: ArrayLike, hours: ArrayLike, sizes: ArrayLike, found: ArrayLike, seed: int = 0
) -> dict[int, Interval]:
    """Saat başına yakalama oranı. Yeterince farklı günde insan görülmeyen saatler atlanır."""
    counts, weights = _count(days, hours, sizes, found)
    return {
        int(hour): day_bootstrap(counts[:, hour], lambda total: _rate(total, weights), seed=seed)
        for hour in np.flatnonzero(_seen_days(counts) >= MIN_GROUPS)
    }


def hour_gap(
    days: ArrayLike,
    hours: ArrayLike,
    sizes: ArrayLike,
    found: ArrayLike,
    confidence: float = 0.95,
    seed: int = 0,
    only: Sequence[int] | None = None,
) -> HourGap:
    """En iyi ve en kötü saatin yakalama oranları arasındaki fark.

    24 saatin 276 çifti var. Bu kadar çok çifte bakınca, saatler eşit olsa bile birinde şans eseri
    büyük fark çıkar. Aralık bu yüzden bütün çiftlerde aynı anda geçerli olacak kadar geniştir ve
    alt sınırı en yüksek çift seçilir. Karar alt sınırla verilir; ortadaki değer en farklı görünen
    çift seçildiği için biraz yüksek çıkar.

    Bakılacak saatler ölçümden önce seçildiyse `only` ile verilir; çift azaldıkça aralık daralır.
    """
    counts, weights = _count(days, hours, sizes, found)
    seen_days = _seen_days(counts)
    usable = np.flatnonzero(seen_days >= MIN_GROUPS)
    if only is not None:
        usable = np.intersect1d(usable, only)
    if len(usable) < 2:
        raise ValueError("Karşılaştırmaya yetecek kadar günü olan iki saat yok.")
    counts, seen_days = counts[:, usable], seen_days[usable]

    rates = _rate(counts.sum(axis=0), weights)
    gaps = rates[:, None] - rates  # satırdaki saat sütundakinden ne kadar iyi
    with np.errstate(invalid="ignore"):  # köşegende saat kendisiyle karşılaşır: 0/0
        moved = _rate(resample_days(counts, seed), weights)
        shifts = moved[:, :, None] - moved[:, None, :] - gaps
        error = np.nanstd(shifts, axis=0)
        limit = np.nanquantile(np.nanmax(shifts / error, axis=(1, 2)), confidence)

    margin = error * widen(limit, np.minimum(seen_days[:, None], seen_days))
    low = gaps - margin
    np.fill_diagonal(low, -np.inf)
    pair = np.unravel_index(low.argmax(), low.shape)
    best, worst = usable[list(pair)].tolist()
    gap = Interval(float(gaps[pair]), float(low[pair]), float(gaps[pair] + margin[pair]))
    return HourGap(best, worst, gap)


def _count(
    days: ArrayLike, hours: ArrayLike, sizes: ArrayLike, found: ArrayLike
) -> tuple[np.ndarray, np.ndarray]:
    """(gün, saat, boy grubu, [bulunan, görülen]) sayımları ve boy gruplarının ağırlığı."""
    day_names, day = np.unique(np.asarray(days), return_inverse=True)
    size_names, size = np.unique(np.asarray(sizes), return_inverse=True)
    shape = (len(day_names), HOURS, len(size_names))
    cell = np.ravel_multi_index((day, np.asarray(hours), size), shape)
    seen = np.bincount(cell, minlength=np.prod(shape))
    hits = np.bincount(cell, weights=np.asarray(found, float), minlength=np.prod(shape))
    counts = np.stack([hits, seen], axis=-1).reshape(*shape, 2)
    return counts, counts[..., 1].sum(axis=(0, 1))


def _seen_days(counts: np.ndarray) -> np.ndarray:
    """Her saatte, en seyrek boy grubundan insanın kaç farklı günde görüldüğü."""
    return (counts[..., 1] > 0).sum(axis=0).min(axis=-1)


def _rate(counts: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Boy gruplarının oranlarını her saatte aynı ağırlıklarla birleştirir."""
    hits, seen = counts[..., 0], counts[..., 1]
    share = weights * (seen > 0)
    return (share * hits / np.maximum(seen, 1)).sum(axis=-1) / share.sum(axis=-1)


def iou(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """İki kutu listesindeki her çiftin örtüşme oranı."""
    shared = _shared(first, second)
    areas = [(box[:, 2:] - box[:, :2]).prod(axis=1) for box in (first, second)]
    return shared / (areas[0][:, None] + areas[1][None, :] - shared)


def _shared(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """İki kutu listesindeki her çiftin ortak alanı."""
    low = np.maximum(first[:, None, :2], second[None, :, :2])
    high = np.minimum(first[:, None, 2:], second[None, :, 2:])
    return np.clip(high - low, 0, None).prod(axis=2)
