"""Kapı kararlarında kullanılan istatistikler.

Oran tek başına değil, aralığıyla verilir. Aynı günün kareleri birbirine çok benzer; bin kare bin
ayrı kanıt sayılmaz. Bu yüzden LTD ölçümlerinde aralık gün bazında hesaplanır.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats

MIN_GROUPS = 10  # bundan az günle bootstrap aralığı olduğundan dar çıkar
BATCH = 256  # bootstrap parça parça hesaplanır, büyük veride bellek taşmaz


class Interval(NamedTuple):
    value: float
    low: float
    high: float

    def __str__(self) -> str:
        return f"{self.value:.3f} [{self.low:.3f}, {self.high:.3f}]"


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


def clustered_rate(
    successes: ArrayLike, trials: ArrayLike, confidence: float = 0.95, seed: int = 0
) -> Interval:
    """Günlere dağılmış denemelerde oran. Her eleman bir günün toplamıdır.

    Aralık, günler yeniden örneklenerek bulunur.
    """
    hits, total = np.asarray(successes, float), np.asarray(trials, float)
    if np.any(hits > total):
        raise ValueError("Başarı sayısı deneme sayısını aşıyor.")
    filled = total > 0
    return _bootstrap(
        (hits[filled], total[filled]),
        lambda h, t, axis: h.sum(axis=axis) / t.sum(axis=axis),
        confidence,
        seed,
    )


def rank_agreement(
    predicted: ArrayLike, observed: ArrayLike, confidence: float = 0.95, seed: int = 0
) -> Interval:
    """Harita ile gerçek ölçüm aynı sıralamayı veriyor mu (Spearman)."""
    x, y = np.asarray(predicted, float), np.asarray(observed, float)
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        raise ValueError("Bütün değerler aynı; sıralama karşılaştırılamaz.")
    return _bootstrap((x, y), _spearman, confidence, seed)


def _spearman(x: np.ndarray, y: np.ndarray, axis: int) -> np.ndarray:
    rx, ry = stats.rankdata(x, axis=axis), stats.rankdata(y, axis=axis)
    rx = rx - rx.mean(axis=axis, keepdims=True)
    ry = ry - ry.mean(axis=axis, keepdims=True)
    scale = np.sqrt((rx**2).sum(axis=axis) * (ry**2).sum(axis=axis))
    return (rx * ry).sum(axis=axis) / scale


def _bootstrap(
    samples: tuple[np.ndarray, ...], statistic: Callable, confidence: float, seed: int
) -> Interval:
    if len(samples[0]) < MIN_GROUPS:
        raise ValueError(f"{len(samples[0])} örnekle aralık hesaplanmaz, en az {MIN_GROUPS} topla.")
    result = stats.bootstrap(
        samples,
        statistic,
        paired=True,
        vectorized=True,
        batch=BATCH,
        confidence_level=confidence,
        method="percentile",
        rng=np.random.default_rng(seed),
    )
    low, high = result.confidence_interval
    return Interval(float(statistic(*samples, axis=-1)), float(low), float(high))
