"""Kapı ne kadar küçük bir farkı görebilir? Ölçümden önce hesaplanır.

    uv run scripts/gate_power.py

Günler, saatler ve insanlar gerçek kayıttan gelir; yalnız kimin bulunduğu uydurulur. Saatler arasına
bilinen bir fark konur, ölçüm yapılır, kapının geçip geçmediğine bakılır. Yüzlerce tekrardan, o
büyüklükteki farkın kapıdan geçme olasılığı çıkar.
"""

import tomllib
from concurrent.futures import ProcessPoolExecutor
from functools import cache, partial
from typing import NamedTuple

import numpy as np
from scipy.special import expit

from korsaat.ltd import read_tables
from korsaat.recall import (
    HOURS,
    MIN_HEIGHT,
    crowded,
    enters_gate,
    hour_gap,
    rate_by_hour,
    size_group,
)
from korsaat.runs import ROOT, Run
from korsaat.stats import rate_interval

DATA = ROOT / "data/ltdv2"
GAPS = (0.10, 0.125, 0.15, 0.175, 0.20, 0.25)
REPEATS = 200
EQUAL_REPEATS = 1000  # saatler eşitken "fark var" demek seyrek olmalı; seyrek olay çok deneme ister
WIDTH_REPEATS = 24
BEST_HOUR = 3  # zemin gün doğmadan önce en soğuk; en kötü saat bundan 12 saat sonrası


class Case(NamedTuple):
    """Gerçekte nasıl olduğu bilinmeyen iki şey için bir varsayım."""

    rates: tuple[float, float, float]  # en iyi saatte uzak, orta ve yakın insanın bulunma oranı
    spread: tuple[float, float, float]  # günden güne, klipten klibe, insandan insana oynama (logit)


# İlk iki durum modeller eğitilmeden önce yazıldı. Üçüncüsü ilk ölçümden sonra eklendi: oranlar o
# ölçümden alındı, gün oynaması da saat aralıkları oradaki genişliğe (ortalama 7,1 puan) gelecek
# biçimde seçildi.
CASES = {
    "calm": Case((0.6, 0.8, 0.9), (0.3, 0.5, 1.0)),
    "restless": Case((0.6, 0.8, 0.9), (0.6, 1.0, 2.0)),
    "observed": Case((0.545, 0.857, 0.943), (1.29, 1.0, 2.0)),
}


class People(NamedTuple):
    """Kapı ölçümüne giren her kutunun karesi, günü, klibi, insanı, saati ve boy grubu."""

    frame: np.ndarray
    day: np.ndarray
    clip: np.ndarray
    person: np.ndarray
    hour: np.ndarray
    size: np.ndarray


def main() -> None:
    threshold = gate_thresholds("ilk-adim")["hour_gap_low"]
    params = {"threshold": threshold, "best_hour": BEST_HOUR, "cases": CASES}
    with Run("kapi-gucu", params=params, seed=0) as run, ProcessPoolExecutor() as pool:
        run.add_input(DATA / "frames.csv")
        run.add_input(DATA / "people.csv")
        run.log(**describe())
        for name, case in CASES.items():
            low, high = daily_range(0.8, case.spread)
            run.log(**{f"{name}_daily_low": low, f"{name}_daily_high": high})
            widths = list(pool.map(partial(hour_width, case), range(WIDTH_REPEATS)))
            run.log(**{f"{name}_hour_width": np.mean(widths)})
            lows = list(pool.map(partial(gate_value, 0.0, case), range(EQUAL_REPEATS)))
            log_share(run, f"{name}_equal_hours_claim", np.array(lows) > 0)
            for gap in GAPS:
                lows = list(pool.map(partial(gate_value, gap, case), range(REPEATS)))
                key = f"{name}_gap_{gap * 100:g}_pass".replace(".", "_")
                log_share(run, key, np.array(lows) >= threshold)


def gate_thresholds(gate: str) -> dict[str, float]:
    """Bir kapının kapi.toml dosyasındaki eşikleri."""
    gates = tomllib.loads((ROOT / "kapi.toml").read_text(encoding="utf-8"))["gate"]
    criteria = next(found["criterion"] for found in gates if found["name"] == gate)
    return {criterion["metric"]: criterion["threshold"] for criterion in criteria}


def log_share(run: Run, name: str, hits: np.ndarray) -> None:
    share = rate_interval(int(hits.sum()), len(hits))
    run.log(**share.named(name))
    print(f"{name:28} {share}", flush=True)


def gate_value(gap: float, case: Case, seed: int) -> float:
    """Saatler arasına `gap` kadar fark koyar, kapının baktığı alt sınırı ölçer."""
    people = gate_people()
    away = np.cos(2 * np.pi * (np.arange(HOURS) - BEST_HOUR) / HOURS)  # en iyide 1, en kötüde -1
    rates = np.array(case.rates) - gap * (1 - away[:, None]) / 2
    found = make_up(rates[people.hour, people.size], case.spread, seed)
    return hour_gap(people.day, people.hour, people.size, found, seed=seed).gap.low


def hour_width(case: Case, seed: int) -> float:
    """Saatler eşitken aralıkların ortalama genişliği; gerçek ölçümdekiyle karşılaştırılır."""
    people = gate_people()
    found = make_up(np.array(case.rates)[people.size], case.spread, seed)
    rates = rate_by_hour(people.day, people.hour, people.size, found, seed).values()
    return float(np.mean([rate.high - rate.low for rate in rates]))


def make_up(rates: np.ndarray, spread: tuple[float, float, float], seed: int) -> np.ndarray:
    """Kimin bulunduğunu uydurur. `rates` her insanın ortalamada bulunma olasılığıdır."""
    people = gate_people()
    rng = np.random.default_rng(seed)
    level = center(rates, np.linalg.norm(spread))
    for unit, amount in zip((people.day, people.clip, people.person), spread, strict=True):
        level = level + rng.normal(0, amount, unit.max() + 1)[unit]
    return rng.random(len(level)) < expit(level)


def daily_range(rate: float, spread: tuple[float, float, float]) -> np.ndarray:
    """Ortalaması `rate` olan bir saatin oranı, on günün dokuzunda hangi aralıkta kalıyor."""
    middle = center(np.array(rate), np.linalg.norm(spread))
    return average(middle + np.linalg.norm(spread[:2]) * np.array([-1.645, 1.645]), spread[2])


def center(rates: np.ndarray, spread: float) -> np.ndarray:
    """Oynama eklendiğinde ortalaması istenen orana denk gelen merkez (logit ölçeğinde)."""
    grid = np.linspace(-15, 15, 3001)
    return np.interp(rates, average(grid, spread), grid)


def average(level: np.ndarray, spread: float) -> np.ndarray:
    """Merkezin çevresinde `spread` kadar oynayan bir olasılığın ortalaması."""
    steps, weights = np.polynomial.hermite_e.hermegauss(40)
    return expit(level[..., None] + spread * steps) @ (weights / weights.sum())


@cache
def gate_people() -> People:
    labels, _ = read_tables(DATA)
    inside = enters_gate(labels.person_frame, labels.boxes)
    frame = labels.person_frame[inside]
    clips = np.array([name.rsplit("/", 1)[0] for name in labels.names])
    day, clip, person = (
        np.unique(values, return_inverse=True)[1]
        for values in (labels.days[frame], clips[frame], labels.person_id[inside])
    )
    return People(frame, day, clip, person, labels.hours[frame], size_group(labels.boxes[inside]))


def describe() -> dict[str, float]:
    """Kapı ölçümüne kaç insanın girdiği ve en seyrek saatte kaç gün kaldığı."""
    labels, _ = read_tables(DATA)
    people = gate_people()
    cell = np.unique(np.stack([people.day, people.hour, people.size]), axis=1)
    days = np.bincount(cell[1] * 3 + cell[2], minlength=HOURS * 3).reshape(HOURS, 3).min(axis=1)
    return {
        "all_boxes": len(labels.boxes),
        "too_small_boxes": int((labels.boxes[:, 3] < MIN_HEIGHT).sum()),
        "crowded_boxes": int(crowded(labels.person_frame, labels.boxes).sum()),
        "gate_boxes": len(people.day),
        "gate_people": int(people.person.max()) + 1,
        "sparsest_hour": int(days.argmin()),
        "sparsest_hour_days": int(days.min()),
    }


if __name__ == "__main__":
    main()
