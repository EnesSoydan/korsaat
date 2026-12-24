"""Harita kapısı ne kadar küçük bir yer etkisini görebilir? Ölçümden önce hesaplanır.

    uv run scripts/map_power.py

Yöntem scripts/gate_power.py ile aynı: günler, yerler ve insanlar gerçek, kimin bulunduğu uydurma.
Bulunma oranı insanın boyuna bağlıdır; üstüne her hücreye rastgele bir fark eklenir ve bu fark bütün
günlerde aynı kalır. Fark sıfırken harita yalnız uzaklığı söyler, kapıdan geçmemesi gerekir.
"""

from concurrent.futures import ProcessPoolExecutor
from functools import cache, partial
from typing import NamedTuple

import numpy as np
from gate_power import (
    CASES,
    DATA,
    EQUAL_REPEATS,
    REPEATS,
    gate_people,
    gate_thresholds,
    log_share,
    make_up,
)
from scipy.special import expit, logit

from korsaat.ltd import read_tables, read_temperatures
from korsaat.recall import MIN_HEIGHT, enters_gate
from korsaat.runs import Run
from korsaat.scene_map import (
    CELL,
    COLUMNS,
    CONFIDENCE,
    ROWS,
    WARM,
    examine,
    foot_cell,
    map_cells,
)

SPREADS = (0.02, 0.03, 0.04, 0.05, 0.08)  # yerlerin uzaklıktan beklenenden farkı, standart sapma
CASE = CASES["observed"]
SMALL_RATE = 0.151  # 8 pikselden kısa insanların ilk ölçümdeki oranı
DRAWS = 1000  # yalnız oynamanın büyüklüğü gerekiyor, on binine gerek yok


class Scene(NamedTuple):
    """Ölçüme giren her insanın günü, günlerin hangi yarısı, hava, hücresi ve boyu."""

    day: np.ndarray
    half: np.ndarray
    warm: np.ndarray
    cell: np.ndarray
    height: np.ndarray
    on_map: np.ndarray  # haritaya giren hücreler


def main() -> None:
    thresholds = gate_thresholds("harita")
    params = {"thresholds": thresholds, "case": CASE, "cell": CELL, "warm": WARM}
    params["confidence"] = CONFIDENCE
    with Run("harita-gucu", params=params, seed=0) as run:
        run.log(**describe())
        for name in ("frames.csv", "people.csv", "temperatures.csv"):
            run.add_input(DATA / name)
        with ProcessPoolExecutor() as pool:
            for spread in (0.0, *SPREADS):
                repeats = range(REPEATS if spread else EQUAL_REPEATS)
                results = np.array(list(pool.map(partial(gate_values, spread), repeats)))
                agreement, distance, gain_low = np.moveaxis(results, -1, 0)
                similar = agreement.min(axis=1) >= thresholds["map_agreement_halves"]
                better = gain_low.min(axis=1) > thresholds["map_gain_low"]
                key = f"spread_{spread * 100:g}"
                run.log(
                    **{f"{key}_agreement": agreement.mean(), f"{key}_distance": distance.mean()}
                )
                log_share(run, f"{key}_first_condition", similar)
                log_share(run, f"{key}_pass", similar & better)


def gate_values(spread: float, seed: int) -> list[tuple[float, float, float]]:
    """Yerlere `spread` kadar fark koyar; soğuk ve sıcak haritanın kapıdaki sayılarını ölçer."""
    scene = read_scene()
    shift = np.random.default_rng([seed, 1]).normal(0, spread, ROWS * COLUMNS)
    rates = np.clip(height_rate(scene.height) + shift[scene.cell], 0.02, 0.98)
    found = make_up(rates, CASE.spread, seed)
    exams = []
    for here in (~scene.warm, scene.warm):
        people = (column[here] for column in (scene.day, scene.half, scene.cell, scene.height))
        exam = examine(*people, found[here], scene.on_map, seed, DRAWS)
        exams.append((exam.agreement.value, exam.distance.value, exam.gain.low))
    return exams


def height_rate(heights: np.ndarray) -> np.ndarray:
    """Boya göre bulunma oranı: ilk ölçümün dört boy grubundaki oranlarından geçen eğri."""
    middles, rates = height_middles(), (SMALL_RATE, *CASE.rates)
    return expit(np.interp(np.log(heights), np.log(middles), logit(rates)))


@cache
def height_middles() -> tuple[float, ...]:
    """Çok küçük, uzak, orta ve yakın insanların ortanca boyu."""
    labels, _ = read_tables(DATA)
    small = labels.boxes[:, 3][labels.boxes[:, 3] < MIN_HEIGHT]
    size, height = gate_people().size, read_scene().height
    return float(np.median(small)), *(float(np.median(height[size == group])) for group in range(3))


@cache
def read_scene() -> Scene:
    labels, groups = read_tables(DATA)
    people = gate_people()
    inside = enters_gate(labels.person_frame, labels.boxes)
    cell, half = foot_cell(labels.boxes[inside]), groups[people.frame]
    warm = read_temperatures(DATA, labels.names)[people.frame] >= WARM
    on_map = map_cells(cell, people.day, 2 * (half == "B") + warm)
    return Scene(people.day, half, warm, cell, labels.boxes[inside, 3], on_map)


def describe() -> dict[str, float]:
    """Haritaya kaç hücrenin girdiği ve ölçüme giren insanların ne kadarının orada olduğu."""
    scene = read_scene()
    share = np.isin(scene.cell, scene.on_map).mean()
    return {"people": len(scene.cell), "map_cells": len(scene.on_map), "map_share": share}


if __name__ == "__main__":
    main()
