"""Yerleştirme ne kadar iyi olursa `ilk-surum` kapısı geçilir? Ölçümden önce hesaplanır.

    uv run scripts/placement_power.py

Gerçek insanların bulunma sonuçları scripts/map_power.py ile aynı yöntemle uydurulur: boya bağlı
bir oranın üstüne her hücrede bütün günlerde aynı kalan bir fark konur. Konan insanlar aynı boyları
bilir ama bu farkın yalnız bir kısmını yakalar. Hiçbirini yakalamıyorsa kapıdan geçmemesi gerekir.
"""

from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
from gate_power import (
    CASES,
    DATA,
    EQUAL_REPEATS,
    REPEATS,
    center,
    gate_thresholds,
    log_share,
    make_up,
)
from map_power import DRAWS, height_rate, read_scene
from scipy.special import expit

from korsaat.placement import preparation
from korsaat.runs import Run
from korsaat.scene_map import COLUMNS, CONFIDENCE, ROWS, compare_maps

CAPTURED = (0.25, 0.5, 0.75, 1.0)  # yerleştirmenin, yer etkisinden yakaladığı pay
PLACE_SPREAD = 0.05  # yerlerin uzaklıktan beklenenden farkı; ölçülen haritaya yakın olanı
PER_CELL = 400
CASE = CASES["observed"]


def main() -> None:
    thresholds = gate_thresholds("ilk-surum")
    params = {"thresholds": thresholds, "case": CASE, "place_spread": PLACE_SPREAD}
    params |= {"per_cell": PER_CELL, "confidence": CONFIDENCE}
    with Run("yerlestirme-gucu", params=params, seed=0) as run:
        for name in ("frames.csv", "people.csv", "temperatures.csv"):
            run.add_input(DATA / name)
        with ProcessPoolExecutor() as pool:
            for captured in (0.0, *CAPTURED):
                repeats = range(REPEATS if captured else EQUAL_REPEATS)
                results = np.array(list(pool.map(partial(gate_values, captured), repeats)))
                agreement, distance, gain_low = np.moveaxis(results, -1, 0)
                similar = agreement.min(axis=1) >= thresholds["map_agreement"]
                better = gain_low.min(axis=1) > thresholds["map_gain_low"]
                key = f"captured_{captured * 100:g}"
                run.log(
                    **{f"{key}_agreement": agreement.mean(), f"{key}_distance": distance.mean()}
                )
                log_share(run, f"{key}_first_condition", similar)
                log_share(run, f"{key}_pass", similar & better)


def gate_values(captured: float, seed: int) -> list[tuple[float, float, float]]:
    """Soğuk ve sıcak haritanın kapıdaki sayıları."""
    scene = read_scene()
    rng = np.random.default_rng([seed, 2])
    shift = rng.normal(0, PLACE_SPREAD, ROWS * COLUMNS)
    by_height = height_rate(scene.height)
    found = make_up(np.clip(by_height + shift[scene.cell], 0.02, 0.98), CASE.spread, seed)
    prepare = preparation(scene.day)
    exams = []
    for here in (~scene.warm, scene.warm):
        real = tuple(column[here] for column in (scene.day, scene.cell, scene.height, found))
        cells, days = scene.cell[here], np.unique(scene.day[here & ~prepare])
        seen = np.maximum(np.bincount(cells, minlength=len(shift)), 1)
        rates = np.bincount(cells, by_height[here], len(shift)) / seen + captured * shift
        rates = np.clip(rates, 0.02, 0.98)
        placed = place_people(rates, days, scene.on_map, rng)
        exam = compare_maps(real, placed, scene.on_map, seed, DRAWS)
        exams.append((exam.agreement.value, exam.distance.value, exam.gain.low))
    return exams


def place_people(
    rates: np.ndarray, days: np.ndarray, on_map: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Her hücreye rastgele günlerde insan koyar; oran günden güne gerçekteki kadar oynar."""
    cell = np.repeat(on_map, PER_CELL)
    day = rng.integers(len(days), size=len(cell))
    by_day, by_clip, by_person = CASE.spread
    level = center(rates[cell], np.linalg.norm(CASE.spread))
    level = level + rng.normal(0, by_day, len(days))[day]
    level = level + rng.normal(0, np.hypot(by_clip, by_person), len(cell))
    return days[day], cell, rng.random(len(cell)) < expit(level)


if __name__ == "__main__":
    main()
