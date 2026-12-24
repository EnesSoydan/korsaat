"""Küçültülmüş modelin kararları, asıl modelinkilerle insan insan karşılaştırılır.

Aynı insana iki sürüm de baktığı için günden güne oynama farka karışmaz; küçük bir kayıp bile
görünür. Sonuçlar bulundu (1) ya da bulunmadı (0) diye verilir, fark -1, 0 ya da 1 olur.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from korsaat.scene_map import mean_by_day
from korsaat.stats import Interval, day_bootstrap


def equal_alarm_score(alarms: ArrayLike, allowed: int) -> float:
    """Boşa çizilen kutulardan tam `allowed` tanesini geçiren güven eşiği.

    `alarms`, bu kutuların güvenleridir. Küçültme bütün güvenleri biraz kaydırabilir. Eşik aynı
    kalırsa bu kayma, güveni eşiğe yakın olan uzaktaki insanlarda toplanan bir kayıp gibi görünür.
    """
    ordered = np.sort(np.asarray(alarms, float))[::-1]
    if not 0 < allowed < len(ordered):
        raise ValueError(f"{len(ordered)} kutuyla {allowed} yanlış alarmlık eşik bulunamaz.")
    return float(ordered[allowed - 1 : allowed + 1].mean())


def cell_changes(
    days: ArrayLike, cells: ArrayLike, before: ArrayLike, after: ArrayLike
) -> dict[int, Interval]:
    """Her hücrede bulunma oranı ne kadar değişti? Aralık günler yeniden çekilerek bulunur."""
    days, cells = np.asarray(days), np.asarray(cells)
    change = np.asarray(after, float) - np.asarray(before, float)
    return {
        int(cell): mean_by_day(days[cells == cell], change[cells == cell])
        for cell in np.unique(cells)
    }


def surely_lost(changes: dict[int, Interval], limit: float) -> list[int]:
    """Kaybının `limit` değerinden büyük olduğu kesinleşen hücreler."""
    return [cell for cell, change in changes.items() if change.high < -limit]


def gathered(days: ArrayLike, weak: ArrayLike, before: ArrayLike, after: ArrayLike) -> Interval:
    """Zayıf hücrelerdeki değişim ötekilerdekinden ne kadar farklı? Eksiyse kayıp orada toplanır."""
    _, day = np.unique(np.asarray(days), return_inverse=True)
    weak = np.asarray(weak)
    change = np.asarray(after, float) - np.asarray(before, float)
    columns = (change * weak, 1.0 * weak, change * ~weak, 1.0 * ~weak)
    counts = np.stack([np.bincount(day, column) for column in columns], axis=-1)
    return day_bootstrap(
        counts, lambda total: total[..., 0] / total[..., 1] - total[..., 2] / total[..., 3]
    )
