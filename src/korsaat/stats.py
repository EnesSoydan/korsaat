"""Kapı kararlarında kullanılan istatistikler.

Oran tek başına değil, aralığıyla verilir. Aynı günün kareleri birbirine çok benzer; bin kare bin
ayrı kanıt sayılmaz. Bu yüzden LTDv2 ölçümlerinde aralık gün bazında hesaplanır.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from functools import lru_cache
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats

MIN_GROUPS = 10  # bundan az günle aralık güvenilir olmaz
RESAMPLES = 10_000


class Interval(NamedTuple):
    value: float
    low: float
    high: float

    def __str__(self) -> str:
        return f"{self.value:.3f} [{self.low:.3f}, {self.high:.3f}]"

    def named(self, name: str) -> dict[str, float]:
        """Ölçüm kaydına yazılacak üç sayı."""
        return {name: self.value, f"{name}_low": self.low, f"{name}_high": self.high}


def rate_interval(successes: int, trials: int, confidence: float = 0.95) -> Interval:
    """Bağımsız denemelerde oran ve iki yanlı Clopper-Pearson aralığı."""
    if not 0 <= successes <= trials or trials == 0:
        raise ValueError(f"Geçersiz sayım: {trials} denemede {successes} başarı.")
    tail = (1 - confidence) / 2
    misses = trials - successes
    low = stats.beta.ppf(tail, successes, misses + 1) if successes else 0.0
    high = stats.beta.ppf(1 - tail, successes + 1, misses) if misses else 1.0
    return Interval(successes / trials, float(low), float(high))


def trials_for_margin(margin: float, confidence: float = 0.95, expected_rate: float = 0.5) -> int:
    """Bir noktanın yakalama oranını ±margin hassasiyetle bulmak için gereken deneme sayısı."""
    z = stats.norm.ppf((1 + confidence) / 2)
    return math.ceil(z**2 * expected_rate * (1 - expected_rate) / margin**2)


def day_bootstrap(
    counts: ArrayLike,
    statistic: Callable[[np.ndarray], np.ndarray],
    confidence: float = 0.95,
    seed: int = 0,
    draws: int | None = None,
) -> Interval:
    """Günleri yeniden örnekleyerek aralık bulur.

    `counts` dizisinin ilk ekseni gündür; hiç insan görülmeyen günler sayılmaz. `statistic`,
    günler toplandıktan sonra kalan sayılardan sonucu hesaplar ve başa eklenen eksenle de çalışır.
    """
    counts = np.asarray(counts, float)
    counts = counts[counts.reshape(len(counts), -1).any(axis=1)]
    if len(counts) < MIN_GROUPS:
        raise ValueError(f"{len(counts)} günle aralık hesaplanmaz, en az {MIN_GROUPS} topla.")
    with np.errstate(invalid="ignore"):  # hiç insan çekilmeyen tekrar sonuçsuz kalır, atlanır
        values = statistic(resample_days(counts, seed, draws))
    tail = stats.norm.sf(widen(stats.norm.isf((1 - confidence) / 2), len(counts)))
    low, high = np.nanquantile(values, [tail, 1 - tail])
    return Interval(float(statistic(counts.sum(axis=0))), float(low), float(high))


def resample_days(counts: np.ndarray, seed: int = 0, draws: int | None = None) -> np.ndarray:
    """Günleri tekrar tekrar yeniden çeker ve her tekrarın toplamını verir."""
    picks = _picks(len(counts), seed, draws or RESAMPLES)
    return np.tensordot(picks.astype(float), counts, axes=1)


@lru_cache(maxsize=256)
def _picks(days: int, seed: int, draws: int) -> np.ndarray:
    """Her tekrarda her günün kaç kez çekildiği.

    Çekilişler yalnız gün sayısına ve tohuma bağlıdır. Yüzlerce hücrenin aralığı hesaplanırken
    aynıları yeniden üretilmesin diye saklanır.
    """
    picks = np.random.default_rng(seed).multinomial(days, np.full(days, 1 / days), size=draws)
    return picks.astype(np.int16)


def widen(multiplier: ArrayLike, days: ArrayLike) -> np.ndarray:
    """Hata payının çarpanını gün sayısına göre büyütür.

    Az günden hesaplanan hata gerçeğinden küçük çıkar. %95 aralıkta pay on günde %22, yüz günde
    %2 büyür.
    """
    days = np.asarray(days)
    return stats.t.isf(stats.norm.sf(multiplier), days - 1) * np.sqrt(days / (days - 1))


def rank_agreement(
    predicted: ArrayLike, observed: ArrayLike, confidence: float = 0.95, seed: int = 0
) -> Interval:
    """Harita ile gerçek ölçüm aynı sıralamayı veriyor mu (Spearman)."""
    x, y = np.asarray(predicted, float), np.asarray(observed, float)
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        raise ValueError("Bütün değerler aynı; sıralama karşılaştırılamaz.")
    if len(x) < MIN_GROUPS:
        raise ValueError(f"{len(x)} noktayla aralık hesaplanmaz, en az {MIN_GROUPS} topla.")
    result = stats.bootstrap(
        (x, y),
        spearman,
        paired=True,
        vectorized=True,
        batch=256,
        confidence_level=confidence,
        method="percentile",
        rng=np.random.default_rng(seed),
    )
    low, high = result.confidence_interval
    return Interval(float(spearman(x, y, axis=-1)), float(low), float(high))


def spearman(x: np.ndarray, y: np.ndarray, axis: int) -> np.ndarray:
    """İki dizinin sıralama uyumu: 1 aynı sıra, 0 ilgisiz, -1 ters sıra."""
    rx, ry = stats.rankdata(x, axis=axis), stats.rankdata(y, axis=axis)
    rx = rx - rx.mean(axis=axis, keepdims=True)
    ry = ry - ry.mean(axis=axis, keepdims=True)
    scale = np.sqrt((rx**2).sum(axis=axis) * (ry**2).sum(axis=axis))
    return (rx * ry).sum(axis=axis) / scale
