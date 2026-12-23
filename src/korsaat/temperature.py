"""İkinci soru: yakalama oranı soğuk ve sıcak havada farklı mı?

Hesap saatlerinkiyle aynıdır. Saatin yerine sıcaklık parçası geçer; insanlar da uzaklığın yanında
günün dilimine göre eşlenir. Kurallar ve nedenleri docs/tasarim.md dosyasında.

Girdi dizilerinde her etiketli insan bir elemandır: hangi gün, hangi saat, hangi boy grubu, hava kaç
derece, bulundu mu.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from korsaat.recall import HourGap, hour_gap, rate_by_hour
from korsaat.stats import Interval

LIMITS = (1, 6, 10, 15)  # derece; beş parçaya birbirine yakın sayıda kare düşer
COLDEST, WARMEST = 0, len(LIMITS)
PART_HOURS = 6  # gün dört dilim
SHARED = (6, 12)  # derece; iki yılın da her insan grubunda yeterince günü olan aralık
CONFIDENCE = 0.975  # aynı veriye ikinci kez bakılıyor


def temperature_band(celsius: ArrayLike) -> np.ndarray:
    """Hava sıcaklığının parçası: 0 en soğuk, 4 en sıcak."""
    return np.digitize(celsius, LIMITS)


def alike(hours: ArrayLike, sizes: ArrayLike) -> np.ndarray:
    """Birbiriyle karşılaştırılan insanlar: aynı uzaklıkta, günün aynı diliminde görülenler."""
    return 3 * (np.asarray(hours) // PART_HOURS) + np.asarray(sizes)


def rate_by_band(
    days: ArrayLike,
    hours: ArrayLike,
    sizes: ArrayLike,
    celsius: ArrayLike,
    found: ArrayLike,
    seed: int = 0,
) -> dict[int, Interval]:
    """Her sıcaklık parçasında yakalama oranı."""
    return rate_by_hour(days, temperature_band(celsius), alike(hours, sizes), found, seed)


def temperature_gap(
    days: ArrayLike,
    hours: ArrayLike,
    sizes: ArrayLike,
    celsius: ArrayLike,
    found: ArrayLike,
    seed: int = 0,
) -> HourGap:
    """En soğuk ile en sıcak havanın yakalama oranları arasındaki fark.

    `best` ve `worst` sıcaklık parçasıdır. Ortadaki parçalar karşılaştırmaya girmez.
    """
    bands, ends = temperature_band(celsius), (COLDEST, WARMEST)
    return hour_gap(days, bands, alike(hours, sizes), found, CONFIDENCE, seed, only=ends)


def year_gap(
    days: ArrayLike,
    hours: ArrayLike,
    sizes: ArrayLike,
    celsius: ArrayLike,
    found: ArrayLike,
    seed: int = 0,
) -> HourGap:
    """Aynı sıcaklıkta 2020 ile 2021 arasındaki fark; `best` ve `worst` 0 ise 2020, 1 ise 2021.

    Soğuk günler 2021'den, sıcak günler 2020'den geliyor. Arada kamera değiştiyse bu, sıcaklık
    farkı gibi görünür. İki yılın sıcaklığı eşitken kalan fark, böyle bir değişimi ele verir.
    """
    celsius = np.asarray(celsius)
    shared = (celsius >= SHARED[0]) & (celsius < SHARED[1])
    days = np.asarray(days)[shared]
    second_year = (days >= "20210101").astype(int)
    people = alike(hours, sizes)[shared]
    return hour_gap(days, second_year, people, np.asarray(found)[shared], CONFIDENCE, seed)
